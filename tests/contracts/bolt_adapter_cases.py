"""Optional model adapter, mocked backend and explicit real-weight opt-in."""

from dataclasses import replace
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from math import log
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from finthesis.components.models.baselines import Persistence
from finthesis.components.models.optional import chronos_bolt as bolt
from finthesis.components.models.optional.chronos_bolt import ChronosBoltTiny
from finthesis.components.tasks.returns import LogReturnTask
from finthesis.core.catalog import builtin_registry
from finthesis.core.contracts import FeatureBatch,InferenceContext,Observation,TaskRequest
from finthesis.core.research_spec import ComponentRef,TaskPlan
from finthesis.engine.artifacts.records import (
    LabelEvidence,LabelRecord,PredictionEvidence,PredictionRecord,TaskIdentity,
)
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.evaluation.independent import EvaluationPolicy,evaluate_forecast,paired_evaluation
from finthesis.engine.inference.predict import predict_origins
from finthesis.engine.training.handlers import reference_component

START=datetime(2025,1,1,tzinfo=timezone.utc)
DAY=timedelta(days=1)
ASSET="BTC-USD"
TASK=TaskPlan(ComponentRef("task","finthesis/log-return","0.1.0"),2,"utc_day","close")
IDENTITY=TaskIdentity(TASK.component.id,TASK.component.version,2,"utc_day","utc_daily","point","close")


def fixture():
    rows=tuple(Observation(ASSET,START+i*DAY,START+i*DAY,{"close":100+i})
               for i in range(30))
    defined=LogReturnTask().define(TaskRequest(TASK.component.id,2,"utc_day","utc_daily"))
    contexts=tuple(InferenceContext(rows[i].available_at,defined,FeatureBatch(rows[:i+1]),
                                    {ASSET:rows[i+2].observed_at}) for i in range(20,26))
    labels=tuple(LabelRecord(ASSET,rows[i].available_at,rows[i+2].observed_at,rows[i+2].available_at,
                             log(rows[i+2].values["close"])-log(rows[i].values["close"])) for i in range(20,26))
    return contexts,labels


class FixtureBackend:
    """Artificial arithmetic test double; not Chronos-Bolt or model-quality evidence."""
    def __init__(self):
        self.calls=[]
    def predict_median(self,closes,horizon):
        self.calls.append((closes,horizon))
        return tuple(closes[-1]+i for i in range(1,horizon+1))


def matched_report(store,model,contexts,labels):
    refs=[]
    for candidate in (Persistence(),model):
        manifest=candidate.manifest
        params={} if isinstance(candidate,Persistence) else {
            "checkpoint_path":model.checkpoint_path,"context_length":model.context_length}
        ref=ComponentRef("model",manifest.id,manifest.version,params)
        predictions=predict_origins(candidate,ref,TASK,contexts)
        evidence=PredictionEvidence(IDENTITY,manifest.id,manifest.version,
            tuple(PredictionRecord(row.asset,row.origin_at,row.target_end,value=row.value) for row in predictions.rows))
        refs.append(store.put("predictions",evidence))
    cutoff=START+30*DAY
    label_ref=store.put("settled_labels",LabelEvidence(IDENTITY,cutoff,labels))
    policy=EvaluationPolicy(cutoff,block_length=2,minimum_origins=4,bootstrap_resamples=100)
    metrics=tuple(evaluate_forecast(store,ref,label_ref,policy).metric_ref for ref in refs)
    return paired_evaluation(store,*metrics,policy)


class BoltAdapterTests(unittest.TestCase):
    def test_catalog_dispatch_and_mock_baseline_parity(self):
        registry=builtin_registry()
        descriptor=registry.lookup(ChronosBoltTiny.manifest.id,family="model",version="0.1.0")
        self.assertEqual(descriptor.manifest,ChronosBoltTiny.manifest)
        model=reference_component(ComponentRef("model",descriptor.manifest.id,"0.1.0",
                                                {"checkpoint_path":"not-a-real-model","context_length":16}))
        contexts,labels=fixture()
        backend=FixtureBackend()
        with TemporaryDirectory() as directory,patch.object(model,"_load_backend",return_value=backend):
            report=matched_report(ArtifactStore(directory),model,contexts,labels)
        self.assertEqual(report.expected_count,6)
        self.assertEqual(report.matched_count,6)
        mae=next(metric for metric in report.metrics if metric.name=="mae")
        self.assertGreater(mae.baseline,0)
        self.assertAlmostEqual(mae.candidate,0)
        self.assertEqual(backend.calls[0],(tuple(100+i for i in range(5,21)),2))
        self.assertEqual(len(backend.calls),6)

    def test_durable_sequence_inference_keeps_exact_history(self):
        from finthesis.components.datasets.local import FileBars
        from finthesis.core.research_spec import Budget,DataPlan,InferPlan,ResearchSpec,TimeRange
        from finthesis.engine.runtime.executor import LocalExecutor,LocalRunStore
        from finthesis.engine.runtime.planner import compile_plan
        from finthesis.engine.training.handlers import ForecastHandlers,persist_forecast_binding
        from finthesis.engine.training.materialize import ForecastOrigin,ForecastPolicy,resolve_forecast_data
        with TemporaryDirectory() as directory:
            root=Path(directory)
            path=root/"bars.csv"
            path.write_text("asset,observed_at,available_at,open,high,low,close,volume\n"+
                            "".join(f"{ASSET},{(START+i*DAY).isoformat()},{(START+i*DAY).isoformat()},"
                                    f"{100+i},{101+i},{99+i},{100+i},1000\n" for i in range(30)))
            params={"path":str(path),"source_revision":"synthetic-bolt","license":"MIT",
                    "price_unit":"synthetic USD","volume_unit":"synthetic units"}
            provider=FileBars(**params)
            end=START+30*DAY
            data=DataPlan(ComponentRef("dataset","finthesis/local-bars","0.1.0",params),
                          TimeRange(START,end),(ASSET,),())
            model_ref=ComponentRef("model",ChronosBoltTiny.manifest.id,"0.1.0",
                                  {"checkpoint_path":"mock-only","context_length":16})
            spec=ResearchSpec(end,"UTC","utc_daily",42,Budget(60,1,0,False),InferPlan(data,TASK,model_ref,"offline"))
            registry=builtin_registry()
            plan=compile_plan(spec,registry)
            policy=ForecastPolicy(tuple(ForecastOrigin(START+i*DAY,START+i*DAY) for i in (20,21)),"utc_daily")
            bound=resolve_forecast_data(provider,plan.spec.plan.data,TASK,LogReturnTask(),end,policy)
            store=ArtifactStore(root/"artifacts")
            binding=persist_forecast_binding(store,bound,"dataset:root.bind-data")
            handlers=ForecastHandlers(store,code_sha256="a"*64,registry=registry)
            executor=LocalExecutor(LocalRunStore(root/"runs"),registry,handlers.handlers(),code_sha256="a"*64)
            backend=FixtureBackend()
            with patch.object(ChronosBoltTiny,"_load_backend",return_value=backend):
                result=executor.submit(plan,{"dataset:root.bind-data":store.artifact_value(binding)})
            manifest=store.publish_run(plan,result.record)
            self.assertEqual(manifest.status,"succeeded")
            ref=next(output.artifact for output in manifest.outputs if output.artifact.kind=="predictions")
            evidence=store.read_record(ref)
            self.assertEqual([row.status for row in evidence.records],["ok","ok"])
            self.assertEqual([row.origin_at for row in evidence.records],[START+20*DAY,START+21*DAY])
            self.assertEqual(backend.calls[0],(tuple(100+i for i in range(5,21)),2))
            self.assertAlmostEqual(evidence.records[0].value,log(122)-log(120))

    def test_contract_failures_before_optional_runtime_access(self):
        model=ChronosBoltTiny("not-read",16)
        contexts,_=fixture()
        ctx=contexts[0]
        with patch.object(model,"_load_backend",side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(ValueError,"horizon"):
                model.predict(None,replace(ctx,target_ends={ASSET:ctx.target_ends[ASSET]+DAY}))
            with self.assertRaisesRegex(ValueError,"daily|Daily"):
                model.predict(None,replace(ctx,features=FeatureBatch(ctx.features.rows[:-2]+ctx.features.rows[-1:])))
            with self.assertRaisesRegex(ValueError,"duplicate"):
                model.predict(None,replace(ctx,features=FeatureBatch((*ctx.features.rows,ctx.features.rows[-1]))))
            with self.assertRaisesRegex(ValueError,"Missing"):
                model.predict(None,replace(ctx,features=FeatureBatch(ctx.features.rows[-10:])))
            with self.assertRaisesRegex(ValueError,"point log-return"):
                model.predict(None,replace(ctx,task=replace(ctx.task,output_kind="quantile")))
            shift=365*DAY
            oldrows=tuple(replace(row,observed_at=row.observed_at-shift,available_at=row.available_at-shift)
                          for row in ctx.features.rows)
            with self.assertRaisesRegex(ValueError,"predates"):
                model.predict(None,InferenceContext(ctx.origin_at-shift,ctx.task,FeatureBatch(oldrows),
                                                    {ASSET:ctx.target_ends[ASSET]-shift}))

    def test_exact_local_files_and_offline_backends(self):
        with TemporaryDirectory() as root:
            source,dest=Path(root)/"source",Path(root)/"dest"
            source.mkdir(); dest.mkdir()
            config=b'{"a":1}'
            weights=b"synthetic-test-bytes"
            (source/"config.json").write_bytes(config)
            (source/"model.safetensors").write_bytes(weights)
            with patch.object(bolt,"CONFIG_SHA256",sha256(config).hexdigest()),patch.object(
                    bolt,"MODEL_SHA256",sha256(weights).hexdigest()):
                bolt._verified_files(source,dest)
                self.assertEqual((dest/"model.safetensors").read_bytes(),weights)
                (source/"model.safetensors").write_bytes(b"wrong")
                with self.assertRaisesRegex(ValueError,"safetensors digest"):
                    bolt._verified_files(source,dest)
                (source/"config.json").write_text('{"a":1,"a":1}')
                with self.assertRaisesRegex(ValueError,"Duplicate"):
                    bolt._verified_files(source,dest)
        with patch.object(bolt,"version",side_effect=bolt.PackageNotFoundError("fixture")):
            with self.assertRaisesRegex(RuntimeError,"not installed"):
                bolt._LocalBoltBackend("never-read")

    @unittest.skipUnless(os.environ.get("FINTHESIS_BOLT_CHECKPOINT"),
                         "Real verified checkpoint and optional CPU runtime not provided")
    def test_real_backend_matched_synthetic_smoke(self):
        contexts,labels=fixture()
        model=ChronosBoltTiny(os.environ["FINTHESIS_BOLT_CHECKPOINT"],context_length=16)
        with TemporaryDirectory() as directory:
            report=matched_report(ArtifactStore(directory),model,contexts,labels)
        self.assertEqual(report.matched_count,6)
        self.assertIsNotNone(next(metric for metric in report.metrics if metric.name=="mae").candidate)
        print("Real pinned Chronos-Bolt synthetic smoke, not financial quality evidence:",
              [(metric.name,metric.baseline,metric.candidate) for metric in report.metrics])


if __name__=="__main__":
    unittest.main()
