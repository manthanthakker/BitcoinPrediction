"""Mocked Chronos adapter contract checks; real GPU/CPU weights are not required."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import log
import os
import sys
import unittest
from unittest.mock import patch

from examples.chronos.mock_backend import FixtureMockBackend
from finthesis.components.models.chronos import (
    AdapterWeights, Chronos2LoRA, Chronos2LoRACodec, Chronos2ZeroShot, FineTuneConfig, LocalCPUBackend,
)
from finthesis.components.tasks.returns import LogReturnTask, QuantileLogReturnTask, MANIFEST, QUANTILE_MANIFEST
from finthesis.core.catalog import builtin_registry
from finthesis.core.contracts import (
    FeatureBatch, InferenceContext, Observation, SettledLabel, TaskDefinition, TaskRequest, TrainingContext,
)
from finthesis.core.research_spec import Budget, ComponentRef, DataPlan, InferPlan, ResearchSpec, TaskPlan, TimeRange
from finthesis.core.validation import validate
from finthesis.engine.inference.predict import validate_predictions

START = datetime(2024,1,2,tzinfo=timezone.utc)
DAY = timedelta(days=1)
ASSET = "BTC-USD"


def context(task=None, horizon=2):
    if task is None:
        task = LogReturnTask().define(TaskRequest(MANIFEST.id,horizon,"utc_day","utc_daily"))
    rows = tuple(Observation(ASSET, START+i*DAY, START+i*DAY, {"close": 100+i}) for i in range(40))
    return InferenceContext(rows[-1].available_at, task, FeatureBatch(rows),
                            {ASSET: rows[-1].observed_at+horizon*DAY})


def training():
    task = LogReturnTask().define(TaskRequest(MANIFEST.id,1,"utc_day","utc_daily"))
    labels = tuple(SettledLabel(ASSET, START+i*DAY, START+(i+1)*DAY, START+(i+1)*DAY, .01+i*.0001)
                   for i in range(20))
    return TrainingContext(START+21*DAY, task, FeatureBatch(()), labels)


class ChronosAdapterTests(unittest.TestCase):
    def test_zero_shot_quantiles_terminal_and_point_median(self):
        backend = FixtureMockBackend()
        model = Chronos2ZeroShot("mock-only", context_length=16, backend=backend)
        task = QuantileLogReturnTask().define(TaskRequest(QUANTILE_MANIFEST.id,2,"utc_day","utc_daily"))
        ctx = context(task)
        predictions = model.predict(None,ctx)
        validate_predictions(ctx,predictions)
        rolling = [log(100+i)-log(100+i-2) for i in range(24,40)]
        center = sum(rolling)/len(rolling)+.002
        self.assertAlmostEqual(predictions.rows[0].quantiles[.5],center)
        self.assertAlmostEqual(predictions.rows[0].quantiles[.1],center-.01)
        point = model.predict(None,context()).rows[0]
        self.assertAlmostEqual(point.value,center)
        self.assertFalse(point.quantiles)
        label_rows = (Observation(ASSET, START, START, {"close":100}),
                      Observation(ASSET, START+2*DAY, START+2*DAY, {"close":110}))
        target = QuantileLogReturnTask().labels(task.request,label_rows,START+2*DAY)
        self.assertAlmostEqual(target[0].value,log(1.1))

    def test_invalid_task_shape_horizon_and_history_rejected(self):
        model = Chronos2ZeroShot("mock-only", 16, backend=FixtureMockBackend())
        ctx = context()
        with self.assertRaisesRegex(ValueError,"horizon"):
            model.predict(None,replace(ctx,target_ends={ASSET:ctx.origin_at+DAY}))
        broken = FeatureBatch(ctx.features.rows[:-2]+ctx.features.rows[-1:])
        with self.assertRaisesRegex(ValueError,"contiguous"):
            model.predict(None,replace(ctx,features=broken))
        probability = TaskDefinition(TaskRequest("finthesis/direction-up",2,"utc_day","utc_daily"),"probability")
        with self.assertRaises(ValueError):
            model.predict(None,context(probability))
        session = TaskDefinition(TaskRequest(MANIFEST.id,2,"session","xnys"),"point")
        with self.assertRaises(ValueError):
            model.predict(None,context(session))
        class Crossing(FixtureMockBackend):
            def quantiles(self,*args,**kwargs):
                return ((1.,0.,-1.),(1.,0.,-1.))
        with self.assertRaisesRegex(ValueError,"Crossing"):
            Chronos2ZeroShot("mock",16,backend=Crossing()).predict(None,ctx)

    def test_train_only_lora_safe_codec_and_mock_cannot_load_real(self):
        backend = FixtureMockBackend()
        model = Chronos2LoRA("mock-only",context_length=16,backend=backend,steps=1)
        train = training()
        state = model.fit(train)
        self.assertEqual(backend.training_histories,(tuple(label.value for label in train.labels),))
        codec = Chronos2LoRACodec()
        payload = codec.encode(state,train.task,train.cutoff)
        restored = codec.decode(payload,train.task,train.cutoff)
        self.assertEqual(state,restored)
        with self.assertRaisesRegex(ValueError,"checksum"):
            codec.decode({**payload,"sha256":"0"*64},train.task,train.cutoff)
        with self.assertRaisesRegex(ValueError,"revision"):
            codec.decode({**payload,"base_revision":"other"},train.task,train.cutoff)
        ctx = context(train.task,1)
        prediction = model.predict(restored,ctx)
        validate_predictions(ctx,prediction)
        real = LocalCPUBackend("not-read")
        with self.assertRaisesRegex(ValueError,"Fixture mock"):
            real._restore(restored.adapter)
        with self.assertRaisesRegex(ValueError,"future-fitted"):
            model.predict(replace(state,cutoff=ctx.origin_at+DAY),ctx)
        with self.assertRaisesRegex(ValueError,"contiguous"):
            model.fit(replace(train,labels=train.labels[:17]+train.labels[18:]))
        with self.assertRaises(ValueError):
            FineTuneConfig(steps=1000)

    def test_sequence_materialization_causal_and_label_free(self):
        from finthesis.components.datasets.local import SyntheticBars
        from finthesis.engine.training.materialize import (
            ForecastOrigin, ForecastPolicy, materialize_origins,
            materialize_sequence_origins, resolve_forecast_data,
        )
        data=DataPlan(ComponentRef("dataset","finthesis/synthetic-bars","0.1.0"),
                      TimeRange(START,START+40*DAY),(ASSET,),())
        task=TaskPlan(ComponentRef("task",MANIFEST.id,"0.1.0"),1,"utc_day","close")
        decision=START+35*DAY
        policy=ForecastPolicy((ForecastOrigin(decision,decision),),"utc_daily")
        bound=resolve_forecast_data(SyntheticBars(),data,task,LogReturnTask(),START+40*DAY,policy)
        normal=materialize_origins(bound,())
        sequence=materialize_sequence_origins(bound,())
        self.assertEqual(len(normal[0].features.rows),1)
        self.assertEqual(len(sequence[0].features.rows),36)
        self.assertFalse(bound.label_snapshots)
        self.assertFalse(hasattr(sequence[0],"labels"))
        self.assertTrue(all(row.available_at<=decision for row in sequence[0].features.rows))
        self.assertEqual(normal[0].target_ends,sequence[0].target_ends)
        forecast=Chronos2ZeroShot("fixture",16,backend=FixtureMockBackend()).predict(None,sequence[0])
        validate_predictions(sequence[0],forecast)

    def test_peft_offline_guard_restores_environment(self):
        from finthesis.components.models.chronos import _offline_hub
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
            with self.assertRaises(RuntimeError), _offline_hub():
                self.assertEqual(os.environ["HF_HUB_OFFLINE"],"1")
                raise RuntimeError("fit failed")
            self.assertEqual(os.environ["HF_HUB_OFFLINE"],"0")

    def test_optional_dependency_failure_and_registry_task_compatibility(self):
        self.assertNotIn("chronos",sys.modules)
        with self.assertRaisesRegex(RuntimeError,"pinned requirements-chronos2"):
            LocalCPUBackend("not-read")._load()
        registry = builtin_registry()
        data = DataPlan(ComponentRef("dataset","finthesis/synthetic-bars","0.1.0"),
                        TimeRange(START,START+40*DAY),(ASSET,),())
        plan = InferPlan(data,TaskPlan(ComponentRef("task",QUANTILE_MANIFEST.id,"0.1.0"),2,"utc_day","close"),
                         ComponentRef("model","finthesis/chronos2-zero-shot","0.1.0",{"checkpoint_path":"local-only"}),
                         "offline")
        spec=ResearchSpec(START+40*DAY,"UTC","utc_daily",42,Budget(60,1,0,False),plan)
        self.assertTrue(validate(spec,registry).valid)
        plan=replace(plan,task=TaskPlan(ComponentRef("task","finthesis/direction-up","0.1.0"),2,"utc_day","close"))
        self.assertFalse(validate(replace(spec,plan=plan),registry).valid)


if __name__ == "__main__":
    unittest.main()
