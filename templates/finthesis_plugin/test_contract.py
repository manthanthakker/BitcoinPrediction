"""Offline golden and fail-closed contract checks; copy with the component."""
from dataclasses import replace
from datetime import datetime,timedelta,timezone
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

# Source checkout discovery runs from the repository root without an
# installed wheel. A copied template instead uses the installed package.
source = Path(__file__).resolve().parents[2] / 'src'
if (source / 'finthesis' / '__init__.py').is_file():
    sys.path.insert(0, str(source))

from finthesis.components.datasets.local import SyntheticBars
from finthesis.core.catalog import builtin_registry
from finthesis.core.contracts import (
    DataRequest,DecisionContext,EvaluationContext,FeatureBatch,InferenceContext,
    Observation,ObservationContext,TaskRequest,TaskDefinition,Prediction,PredictionBatch,SettledLabel,
)
from finthesis.sdk import (
    ResearchClient,ResearchSpec,Budget,DataPlan,ComponentRef,InferPlan,TaskPlan,TimeRange,ForecastPolicy,
)
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.runtime.executor import LocalExecutor,LocalRunStore
from finthesis.engine.training.handlers import ForecastHandlers,reference_component
from finthesis.engine.training.materialize import ForecastOrigin

from . import dataset,feature,task,model,strategy,evaluator
from .catalog import local_registry

D=datetime(2025,1,1,tzinfo=timezone.utc)
DAY=timedelta(days=1)


class ScaffoldContracts(unittest.TestCase):
    def test_dataset_provenance_and_future_guard(self):
        provider=dataset.TemplateDataset()
        request=DataRequest(("SYNTH",),D,D+4*DAY,D+DAY,"utc_daily")
        snapshot=provider.snapshot(request)
        self.assertEqual(len(snapshot.observations),2)
        self.assertEqual(snapshot.metadata.provider_id,dataset.MANIFEST.id)
        self.assertEqual(snapshot.metadata.license,"MIT")
        self.assertEqual(snapshot,provider.snapshot(request))
        self.assertTrue(all(row.available_at<=request.as_of for row in snapshot.observations))

    def test_feature_point_in_time_and_scale(self):
        original=Observation("SYNTH",D,D,{"close":3.})
        context=ObservationContext(D,(original,))
        result=feature.ScaledClose(2.).transform(context)
        self.assertEqual(result.rows,(Observation("SYNTH",D,D,{"scaled_close":6.}),))
        self.assertEqual(dict(original.values),{"close":3.})
        with self.assertRaises(ValueError):ObservationContext(D,(replace(original,available_at=D+DAY),))
        with self.assertRaises(ValueError):feature.ScaledClose(float("inf"))
        with self.assertRaises(ValueError):feature.ScaledClose().transform(
            ObservationContext(D,(replace(original,values={"close":float("nan")}),)))

    def test_task_exact_labels_and_maturity(self):
        target=task.TemplateReturnTask()
        request=TaskRequest(task.MANIFEST.id,1,"utc_day","utc_daily")
        observed=tuple(Observation("SYNTH",D+i*DAY,D+i*DAY,{"close":100+i}) for i in range(3))
        labels=target.labels(request,observed,D+DAY)
        self.assertEqual(len(labels),1)
        self.assertEqual(labels[0].target_end,D+DAY)
        self.assertAlmostEqual(labels[0].value,log(101)-log(100))
        self.assertFalse(target.labels(request,observed,D))

    def test_model_exact_cohort_inference_only(self):
        definition=TaskDefinition(TaskRequest("finthesis/log-return",1,"utc_day","utc_daily"),"point")
        context=InferenceContext(D,definition,FeatureBatch(()),{"SYNTH":D+DAY})
        rows=model.ConstantReturn(.01).predict(None,context).rows
        self.assertEqual(rows,(Prediction("SYNTH",D,D+DAY,value=.01),))
        with self.assertRaises(ValueError):model.ConstantReturn().predict({},context)
        with self.assertRaises(ValueError):model.ConstantReturn().predict(None,replace(context,target_ends={}))

    def test_strategy_signal_not_order_and_weight_limits(self):
        context=DecisionContext(D,FeatureBatch((Observation("SYNTH",D,D,{"close":100}),)))
        signal=strategy.FixedExposure("SYNTH",.5).signal(context)[0]
        self.assertEqual((signal.asset,signal.decision_at,signal.target_weight),("SYNTH",D,.5))
        with self.assertRaises(ValueError):strategy.FixedExposure("SYNTH",1.1)
        with self.assertRaises(ValueError):strategy.FixedExposure("OTHER").signal(context)

    def test_evaluator_units_and_mismatch(self):
        context=EvaluationContext(D+DAY,PredictionBatch((Prediction("SYNTH",D,D+DAY,value=.02),)),
                                  (SettledLabel("SYNTH",D,D+DAY,D+DAY,.01),))
        self.assertAlmostEqual(evaluator.MAEBasisPoints().evaluate(context).values["mae_bps"],100.)
        with self.assertRaises(ValueError):evaluator.MAEBasisPoints().evaluate(replace(context,labels=()))

    def test_registry_and_explicit_local_feature_in_full_runtime(self):
        registered=local_registry()
        self.assertEqual({item["family"] for item in registered.discover() if item["id"].startswith("template/")},
                         {"dataset","feature","task","model","strategy","evaluator"})
        # Register precisely one local feature without editing core or engine.
        registry=builtin_registry()
        registry.register(feature.DESCRIPTOR)
        code="a"*64  # Test fixture identity only; use actual source hash in real research.
        start=datetime(2024,1,2,tzinfo=timezone.utc); end=start+40*DAY
        data=DataPlan(ComponentRef("dataset","finthesis/synthetic-bars","0.1.0"),
                      TimeRange(start,end),("BTC-USD",),
                      (ComponentRef("feature",feature.MANIFEST.id,"0.1.0",{"scale":3.}),))
        task_ref=TaskPlan(ComponentRef("task","finthesis/log-return","0.1.0"),1,"utc_day","close")
        spec=ResearchSpec(end,"UTC","utc_daily",42,Budget(20,1,0,False),
                          InferPlan(data,task_ref,ComponentRef("model","finthesis/persistence","0.1.0"),"offline"))
        def resolver(ref):
            if ref.id==feature.MANIFEST.id and ref.version==feature.MANIFEST.version:
                return feature.ScaledClose(**dict(ref.parameters))
            return reference_component(ref)
        with TemporaryDirectory() as directory:
            store=ArtifactStore(Path(directory)/"artifacts")
            handlers=ForecastHandlers(store,code_sha256=code,registry=registry,resolve_component=resolver)
            executor=LocalExecutor(LocalRunStore(Path(directory)/"runtime"),registry,handlers.handlers(),code_sha256=code)
            client=ResearchClient(registry,executor,store)
            self.assertTrue(client.validate(spec).valid)
            plan=client.plan(spec)
            origin=start+20*DAY
            policy=ForecastPolicy((ForecastOrigin(origin,origin),),"utc_daily")
            binding=client.bind_forecast(plan,"root",SyntheticBars(),policy)
            run=client.submit(plan,{"dataset:root.bind-data":binding})
            self.assertEqual(run.record.status,"succeeded")
            saved=next(item.artifact for item in run.manifest.outputs if item.artifact.kind=="inference_context")
            row=client.get_artifact(saved)["contexts"][0]["features"]["rows"][0]
            self.assertAlmostEqual(row["values"]["scaled_close"],360.)
            self.assertEqual(row["values"]["close"],120.)


if __name__=="__main__":
    unittest.main()
