"""Chronological split, train-only transforms, and held-out leakage regressions."""

from dataclasses import replace
from datetime import datetime,timedelta,timezone
import unittest

from finthesis.components.models.baselines import HistoricalMean
from finthesis.core.contracts import (
    FeatureBatch, InferenceContext, Observation, Prediction, PredictionBatch,
    SettledLabel, TaskDefinition, TaskRequest,
)
from finthesis.engine.training.splits import (
    FoldWindow, SplitSchedule, Standardize, StandardizationState, origin_context, prepare_splits, walk_forward_schedules,
)

D=datetime(2024,1,1,tzinfo=timezone.utc)
DAY=timedelta(days=1)
MINUTE=timedelta(minutes=1)
ASSET="BTC-USD"
TASK=TaskDefinition(TaskRequest("finthesis/log-return",2,"utc_day","utc_daily"),"point")


def at(i): return D+i*DAY


def window(a,b): return FoldWindow(at(a),at(b))


SCHEDULE=SplitSchedule(window(0,5),window(5,9),window(9,13),window(13,17),at(18))


def origin(i,price=None,asset=ASSET):
    price=100+i if price is None else price
    return origin_context(TASK,at(i),FeatureBatch((Observation(asset,at(i),at(i),
                                                              {"close":price}),)),
                          {asset:at(i+2)},source_closes={asset:at(i)})


def label(i,value=None,delay=0,asset=ASSET):
    return SettledLabel(asset,at(i),at(i+2),at(i+2+delay),float(i)/100 if value is None else value)


def inputs():
    origins=tuple(origin(i) for i in range(17))
    labels=tuple(label(i,delay=2 if i in (2,6) else 1 if i==16 else 0)
                 for i in range(17) if i!=15)
    return origins,labels


def predict(contexts,value=0.0):
    return PredictionBatch(tuple(Prediction(asset,ctx.origin_at,end,value)
                                for ctx in contexts for asset,end in ctx.target_ends.items()))


class SplitTests(unittest.TestCase):
    def test_purged_training_horizon_settlement_and_exact_join(self):
        origins,labels=inputs()
        bundle=prepare_splits(SCHEDULE,TASK,origins,labels)
        data=bundle.inputs
        self.assertEqual([row.origin_at for row in data.training.labels],[at(0),at(1)])
        self.assertEqual([row.observed_at for row in data.training.features.rows],[at(0),at(1)])
        self.assertEqual([row.available_at for row in data.training.features.rows],[at(0),at(1)])
        self.assertEqual(data.training.cutoff,at(5))
        self.assertEqual(data.purged_training_targets,3) # 2 horizon, one unsettled
        self.assertEqual(data.purged_validation_targets,2)
        self.assertEqual(data.purged_calibration_targets,2)
        self.assertEqual([ctx.origin_at for ctx in data.validation],[at(5),at(6)])
        self.assertEqual([ctx.origin_at for ctx in data.calibration],[at(9),at(10)])
        self.assertEqual([ctx.origin_at for ctx in data.test],[at(i) for i in range(13,17)])
        for context in (*data.validation,*data.calibration,*data.test):
            self.assertFalse(hasattr(context,"labels"))
            self.assertTrue(all(row.available_at<=context.origin_at for row in context.features.rows))

    def test_training_only_standardization_independent_of_heldout_prices_and_labels(self):
        origins,labels=inputs()
        transform=Standardize(("close",))
        a=prepare_splits(SCHEDULE,TASK,origins,labels,transform=transform)
        changed_origins=tuple(ctx if i<5 else origin(i,price=1e6+i) for i,ctx in enumerate(origins))
        changed_labels=tuple(row if row.origin_at<at(5) else replace(row,value=99999.)
                             for row in labels)
        b=prepare_splits(SCHEDULE,TASK,changed_origins,changed_labels,transform=transform)
        self.assertEqual(a.inputs.training,b.inputs.training)
        self.assertEqual(a.inputs.transform_state,b.inputs.transform_state)
        self.assertEqual(a.inputs.transform_state.means,(100.5,))
        self.assertEqual(a.inputs.transform_state.scales,(.5,))
        self.assertEqual([r.values["close"] for r in a.inputs.training.features.rows],[-1,1])
        self.assertEqual(a.inputs.test[0].features.rows[0].values["close"],25)
        self.assertNotEqual(a.inputs.test[0].features,b.inputs.test[0].features)
        # Baseline model sees only selected train labels; test outcomes never passed.
        model=HistoricalMean()
        state_a=model.fit(a.inputs.training)
        state_b=model.fit(b.inputs.training)
        self.assertEqual(state_a,state_b)
        self.assertEqual(model.predict(state_a,a.inputs.test[0]),model.predict(state_b,b.inputs.test[0]))

    def test_transform_fit_once_and_invalid_future_output_rejected(self):
        origins,labels=inputs()
        class SpyTransform:
            def __init__(self): self.fits=[]; self.transforms=[]
            def fit(self,batch):
                self.fits.append(batch)
                self.assert_no_labels=not hasattr(batch,"labels")
                return "state"
            def transform(self,state,context):
                if state!="state" or hasattr(context,"labels"): raise AssertionError("leaked")
                self.transforms.append(context)
                return FeatureBatch(context.observations)
        spy=SpyTransform()
        prepare_splits(SCHEDULE,TASK,origins,labels,transform=spy)
        self.assertEqual(len(spy.fits),1)
        self.assertTrue(spy.assert_no_labels)
        self.assertEqual([r.observed_at for r in spy.fits[0].rows],[at(0),at(1)])
        self.assertTrue(all(all(r.available_at<=c.as_of for r in c.observations) for c in spy.transforms))
        class Future(SpyTransform):
            def transform(self,state,context):
                row=context.observations[-1]
                return FeatureBatch((Observation(row.asset,row.observed_at,row.available_at+DAY,row.values),))
        with self.assertRaisesRegex(ValueError,"identities"):
            prepare_splits(SCHEDULE,TASK,origins,labels,transform=Future())

    def test_state_validation_and_mutating_transform_isolation(self):
        for means,scales in (((),(1,)),((0,),()),((0,),(0,)),((0,),(-1,)),
                             ((float("nan"),),(1,)),((0,),(float("inf"),))):
            with self.subTest(means=means,scales=scales),self.assertRaises(ValueError):
                StandardizationState(("close",),means,scales)
        fields=["close"]
        means=[1]
        scales=[2]
        state=StandardizationState(fields,means,scales)
        means[0]=99
        scales[0]=99
        fields[0]="other"
        self.assertEqual(state,StandardizationState(("close",),(1,),(2,)))

        class MutatingTransform:
            def fit(self,features):
                self.saved={"count":0}
                return self.saved
            def transform(self,state,context):
                state["count"]+=1
                return FeatureBatch(tuple(Observation(row.asset,row.observed_at,row.available_at,
                                                      {"close":row.values["close"]+state["count"]})
                                          for row in context.observations))
        origins,labels=inputs()
        transform=MutatingTransform()
        result=prepare_splits(SCHEDULE,TASK,origins,labels,transform=transform)
        self.assertEqual(result.inputs.transform_state,{"count":0})
        self.assertEqual(transform.saved,{"count":0})
        self.assertEqual([row.values["close"] for row in result.inputs.training.features.rows],[101,102])
        self.assertEqual([ctx.features.rows[0].values["close"] for ctx in result.inputs.test],
                         [114,115,116,117])

        class Uncopyable:
            def __deepcopy__(self,memo): raise TypeError("no copy")
        class BadTransform(MutatingTransform):
            def fit(self,features): return Uncopyable()
        with self.assertRaisesRegex(ValueError,"defensive deepcopy"):
            prepare_splits(SCHEDULE,TASK,origins,labels,transform=BadTransform())

    def test_sealed_evaluation_requires_exact_predictions_and_settlement(self):
        origins,labels=inputs()
        bundle=prepare_splits(SCHEDULE,TASK,origins,labels)
        self.assertFalse(hasattr(bundle.evaluation,"labels"))
        full=predict(bundle.inputs.test)
        with self.assertRaisesRegex(ValueError,"cohort"):
            bundle.evaluation.evaluate("test",PredictionBatch(full.rows[:-1]))
        with self.assertRaisesRegex(ValueError,"cohort"):
            bundle.evaluation.evaluate("test",predict(bundle.inputs.validation))
        with self.assertRaisesRegex(ValueError,"authorization"):
            bundle.evaluation.evaluate("test",full,as_of=at(19))
        with self.assertRaisesRegex(ValueError,"originate"):
            bundle.evaluation.evaluate("test",full,as_of=at(14))
        result=bundle.evaluation.evaluate("test",full)
        self.assertEqual([r.origin_at for r in result.context.labels],[at(13),at(14)])
        self.assertEqual([r.origin_at for r in result.context.predictions.rows],[at(13),at(14)])
        self.assertEqual([key[1] for key in result.pending],[at(15),at(16)])
        earlier=bundle.evaluation.evaluate("test",full,as_of=at(16))
        self.assertEqual(len(earlier.context.labels),2)
        val=bundle.evaluation.evaluate("validation",predict(bundle.inputs.validation))
        self.assertEqual([r.origin_at for r in val.context.labels],[at(5)])
        self.assertEqual([key[1] for key in val.pending],[at(6)])
        with self.assertRaises(ValueError):
            bundle.evaluation.evaluate("test",predict(bundle.inputs.test,float("nan")))

    def test_holdout_label_values_not_read_until_evaluation(self):
        origins,labels=inputs()
        normal=prepare_splits(SCHEDULE,TASK,origins,labels)
        mutated=tuple(replace(row,value=float("nan")) if row.origin_at==at(13) else row for row in labels)
        sealed=prepare_splits(SCHEDULE,TASK,origins,mutated)
        self.assertEqual(normal.inputs,sealed.inputs)
        with self.assertRaisesRegex(ValueError,"finite"):
            sealed.evaluation.evaluate("test",predict(sealed.inputs.test))
        invalid_train=tuple(replace(row,value=float("nan")) if row.origin_at==at(0) else row
                            for row in labels)
        with self.assertRaisesRegex(ValueError,"finite"):
            prepare_splits(SCHEDULE,TASK,origins,invalid_train)

    def test_origin_materialization_delayed_availability_stale_and_future_injection(self):
        observed=at(0)
        decision=observed+MINUTE
        rows=(Observation(ASSET,observed,decision,{"close":100}),
              Observation(ASSET,observed,decision,{"sma":99}))
        context=origin_context(TASK,decision,FeatureBatch(rows),{ASSET:at(2)},
                               source_closes={ASSET:observed})
        self.assertEqual(context.features.rows[0].observed_at,decision)
        self.assertEqual(context.features.rows[0].values,{"close":100.,"sma":99.})
        with self.assertRaisesRegex(ValueError,"Stale"):
            origin_context(TASK,decision,FeatureBatch(rows),{ASSET:at(2)},
                           source_closes={ASSET:at(1)})
        with self.assertRaisesRegex(ValueError,"not available"):
            origin_context(TASK,decision,FeatureBatch(rows+(Observation(ASSET,at(1),at(1),{"close":101}),)),
                           {ASSET:at(2)})
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            origin_context(TASK,decision,FeatureBatch(rows+(Observation(ASSET,observed,decision,{"close":10}),)),
                           {ASSET:at(2)})
        with self.assertRaisesRegex(ValueError,"Missing feature vector"):
            origin_context(TASK,decision,FeatureBatch(rows),{"OTHER":at(2)})

    def test_fold_validation_duplicate_and_wrong_label_target(self):
        origins,labels=inputs()
        with self.assertRaises(ValueError):
            replace(SCHEDULE,validation=window(4,9))
        with self.assertRaises(ValueError):
            replace(SCHEDULE,as_of=at(16))
        with self.assertRaisesRegex(ValueError,"Duplicate forecast origin"):
            prepare_splits(SCHEDULE,TASK,origins+(origins[0],),labels)
        with self.assertRaisesRegex(ValueError,"Duplicate settled label"):
            prepare_splits(SCHEDULE,TASK,origins,labels+(labels[0],))
        wrong=(replace(labels[0],target_end=at(1)),)+labels[1:]
        with self.assertRaisesRegex(ValueError,"endpoint"):
            prepare_splits(SCHEDULE,TASK,origins,wrong)
        with self.assertRaisesRegex(ValueError,"No settled"):
            prepare_splits(SCHEDULE,TASK,origins,tuple(row for row in labels if row.origin_at>=at(5)))
        with self.assertRaisesRegex(ValueError,"No nonoverlapping"):
            prepare_splits(SCHEDULE,TASK,origins[:13],labels)

    def test_walk_forward_uses_actual_origin_instants_and_expanding_or_rolling(self):
        times=tuple(at(i) for i in (0,1,2,5,6,7,8,9,12,13,14,15))
        kwargs=dict(train_size=3,validation_size=2,calibration_size=2,test_size=2,step=2,as_of=at(17))
        expanding=walk_forward_schedules(times,**kwargs)
        rolling=walk_forward_schedules(times,**kwargs,expanding=False)
        self.assertEqual(len(expanding),2)
        self.assertEqual(expanding[0].train.end,at(5))
        self.assertEqual(expanding[0].test.start,at(9))
        self.assertEqual(expanding[1].train.start,at(0))
        self.assertEqual(rolling[1].train.start,at(2))
        with self.assertRaises(ValueError):
            walk_forward_schedules(tuple(reversed(times)),**kwargs)

    def test_multi_asset_target_purge_is_independent_and_training_exact(self):
        origins,labels=inputs()
        first=origins[0]
        other=Observation("OTHER",at(0),at(0),{"close":500})
        # OTHER at the same decision instant crosses the train boundary.
        combined=InferenceContext(first.origin_at,TASK,FeatureBatch(first.features.rows+(other,)),
                                  {ASSET:at(2),"OTHER":at(5)})
        held=SettledLabel("OTHER",at(0),at(5),at(5),.5)
        result=prepare_splits(SCHEDULE,TASK,(combined,)+origins[1:],labels+(held,))
        self.assertTrue(all(row.asset==ASSET for row in result.inputs.training.features.rows))
        self.assertEqual(result.inputs.purged_training_targets,4)


if __name__=="__main__":
    unittest.main()
