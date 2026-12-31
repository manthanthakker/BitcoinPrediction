"""Content integrity, typed evidence, immutable run history and crash regressions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from finthesis.core.catalog import builtin_registry
from finthesis.core.research_spec import Budget,ComponentRef,DataPlan,EvaluatePlan,InferPlan,ResearchSpec,TaskPlan,TimeRange,TrainPlan
from finthesis.engine.artifacts.records import (
    ArtifactRef,CheckpointRecord,CohortRecord,DatasetBindingEvidence,DatasetProvenance,
    EquityEvidence,EquityRecord,LabelEvidence,LabelRecord,MetricEvidence,MetricRecord,
    PredictionEvidence,PredictionRecord,TaskIdentity,canonical,plain,
)
from finthesis.engine.artifacts.store import ArtifactError,ArtifactStore
from finthesis.engine.runtime.executor import ArtifactValue,LocalExecutor,LocalRunStore,OutputRef
from finthesis.engine.runtime.planner import compile_plan

D=datetime(2024,1,2,tzinfo=timezone.utc)
DAY=timedelta(days=1)
ASSET="BTC-USD"
CODE="c"*64
TASK=TaskIdentity("finthesis/log-return","0.1.0",1,"utc_day","utc_daily","point","close")
DATA=DataPlan(ComponentRef("dataset","finthesis/synthetic-bars","0.1.0"),TimeRange(D,D+5*DAY),(ASSET,),())
PLAN_TASK=TaskPlan(ComponentRef("task",TASK.id,TASK.version),1,"utc_day","close")
MODEL=ComponentRef("model","finthesis/persistence","0.1.0")
MEAN=ComponentRef("model","finthesis/historical-mean","0.1.0")
BUDGET=Budget(60,1,0,False)


def spec(plan): return ResearchSpec(D+5*DAY,"UTC","utc_daily",42,BUDGET,plan)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store=ArtifactStore(Path(self.temp.name)/"artifacts")
        self.lifecycle=LocalRunStore(Path(self.temp.name)/"lifecycle")
        self.registry=builtin_registry()

    def binding(self,plan):
        key=plan.required_input_digests()[0]
        raw={"fixture":"synthetic","rows":[{"close":100.0}]}
        source=DatasetProvenance(key,DATA.dataset.id,DATA.dataset.version,"1"*64,"2"*64,"3"*64,
                                 "fixture-v1","MIT","utc_daily",D)
        return self.store.put("dataset_binding",DatasetBindingEvidence((source,),
                              sha256(canonical(raw)).hexdigest(),raw))

    def predictions(self):
        return PredictionEvidence(TASK,MODEL.id,MODEL.version,(
            PredictionRecord(ASSET,D,D+DAY,value=.1),
            PredictionRecord(ASSET,D+DAY,D+2*DAY,value=.2),
        ),snapshot_digests=("2"*64,))

    def labels(self):
        return LabelEvidence(TASK,D+DAY,(LabelRecord(ASSET,D,D+DAY,D+DAY,.15),))

    def test_content_addressed_roundtrip_canonical_and_concurrent(self):
        first=self.store.put("predictions",self.predictions())
        second=self.store.put("predictions",replace(self.predictions(),records=tuple(reversed(self.predictions().records))))
        self.assertEqual(first,second)
        self.assertEqual(self.store.read_record(first),self.predictions())
        self.assertEqual(self.store.resolve(first.kind,first.digest),first)
        value=self.store.artifact_value(first)
        self.assertEqual(self.store.put_value(value),first)
        with self.assertRaisesRegex(ArtifactError,"disagrees"):
            self.store.put_value(ArtifactValue(first.kind,"0"*64,value.value))
        with ThreadPoolExecutor(max_workers=4) as workers:
            results=list(workers.map(lambda _:self.store.put("feature_batch",{"rows":[1,2,3]}),range(8)))
        self.assertEqual(len(set(results)),1)
        self.assertEqual(self.store.read(results[0]),{"rows":[1,2,3]})

    def test_prediction_label_and_checkpoint_validation(self):
        for kwargs in ({"value":float("nan")},{"value":float("inf")},{"value":True},
                       {"value":.2,"quantiles":((.1,2),)},
                       {"status":"pending","value":.2,"reason":"not ready"},
                       {"quantiles":((.1,2),(.9,1))}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                PredictionRecord(ASSET,D,D+DAY,**kwargs)
        with self.assertRaises(ValueError):
            replace(self.predictions(),task=replace(TASK,output_kind="probability"),
                    records=(PredictionRecord(ASSET,D,D+DAY,value=1.2),))
        with self.assertRaises(ValueError):
            replace(self.labels(),as_of=D)
        with self.assertRaises(ValueError):
            replace(self.predictions(),fit_cutoff=D+DAY)
        bad=self.predictions()
        payload=dict(task={"id":TASK.id,"version":TASK.version,"horizon":1,"horizon_unit":"utc_day",
                           "calendar":"utc_daily","output_kind":"point","price_field":"close"},
                     model_id=MODEL.id,model_version=MODEL.version,
                     records=[{"asset":ASSET,"origin_at":D,"target_end":D+DAY,"value":float("nan")}])
        with self.assertRaises(ArtifactError):
            self.store.put("predictions",payload)
        with self.assertRaises(ArtifactError):
            self.store.put("checkpoint",b"pickle bytes are not accepted")
        with self.assertRaises(ValueError):
            DatasetBindingEvidence((),binding_sha256="3"*64,binding_payload={"bad":1})

    def test_metric_sources_and_scored_cohort_verified(self):
        prediction=self.store.put("predictions",self.predictions())
        labels=self.store.put("settled_labels",self.labels())
        cohort=(CohortRecord(ASSET,D,D+DAY),CohortRecord(ASSET,D+DAY,D+2*DAY,"pending","label unsettled"))
        metric=MetricEvidence("forecast",cohort,(MetricRecord("mae",.05,"log return","lower",1),),
                              (prediction,labels),"utc_daily",TASK)
        ref=self.store.put("metrics",metric)
        self.assertEqual(self.store.read_record(ref),metric)
        with self.assertRaisesRegex(ArtifactError,"Scored cohort"):
            self.store.put("metrics",replace(metric,cohort=(cohort[0],replace(cohort[1],status="ok",reason=None)),
                                              metrics=(MetricRecord("mae",.06,"log return","lower",2),)))
        with self.assertRaisesRegex(ArtifactError,"task"):
            self.store.put("metrics",replace(metric,task=replace(TASK,parameters={"custom":True})))
        with self.assertRaises(ValueError):
            replace(metric,metrics=(MetricRecord("mae",.05,"log return","lower",2),))
        equity=self.store.put("equity_ledger",EquityEvidence(ASSET,"utc_daily","USD",D+DAY,(
            EquityRecord(D,D,100,0,0,0,0,0),
            EquityRecord(D+DAY,D+DAY,110,.9,2,.9,1,1),
        )))
        portfolio=MetricEvidence("portfolio",(CohortRecord(ASSET,D,D+DAY),),
                                 (MetricRecord("total_return",.1,"fraction","higher",1),),
                                 (equity,),"utc_daily",currency="USD")
        self.assertEqual(self.store.read_record(self.store.put("metrics",portfolio)),portfolio)
        with self.assertRaisesRegex(ArtifactError,"calendar/currency"):
            self.store.put("metrics",replace(portfolio,currency="EUR"))

    def test_checksum_corruption_missing_and_atomic_publication_failure(self):
        ref=self.store.put("feature_batch",{"rows":[1,2]})
        path=self.store.content/ref.kind/f"{ref.digest}.json"
        path.write_bytes(path.read_bytes()+b" ")
        with self.assertRaisesRegex(ArtifactError,"checksum"):
            self.store.read(ref)
        with self.assertRaisesRegex(ArtifactError,"conflicts"):
            self.store.put("feature_batch",{"rows":[1,2]})
        with self.assertRaises(ArtifactError):
            self.store.resolve("feature_batch","0"*64)
        with self.assertRaises(ArtifactError):
            self.store.resolve("feature_batch","../escape")
        with patch("finthesis.engine.artifacts.store.os.link",side_effect=OSError("simulated publication failure")):
            with self.assertRaises(OSError):
                self.store.put("open_quotes",{"quotes":[1]})
        self.assertEqual(list((self.store.content/"open_quotes").iterdir()),[])

    def test_secret_guard_rejects_metadata_and_credential_text_without_echoing(self):
        for payload in ({"api_key":"private-value"},{"headers":{"Authorization":"private-value"}},
                        {"note":"Bearer private-value"},{"note":"https://user:private-value@example.com"},
                        {"note":"https://example.com?token=private-value"}):
            with self.subTest(payload=payload),self.assertRaises(ArtifactError) as error:
                self.store.put("feature_batch",payload)
            self.assertNotIn("private-value",str(error.exception))
        self.assertFalse((self.store.content/"feature_batch").exists())

    def run_inference(self,fail=False):
        plan=compile_plan(spec(InferPlan(DATA,PLAN_TASK,MODEL,"offline")),self.registry)
        binding=self.binding(plan)
        resolved={plan.required_input_digests()[0]:self.store.artifact_value(binding)}
        def bind(stage,values,context): return {"result":context.resolved_dataset}
        def context(stage,values,context):
            return {"result":self.store.artifact_value(self.store.put("inference_context",{"origin":"fixture"}))}
        def predict(stage,values,context):
            if fail: raise RuntimeError("private bearer password")
            return {"result":self.store.artifact_value(self.store.put("predictions",self.predictions()))}
        executor=LocalExecutor(self.lifecycle,self.registry,{"bind-data":bind,"inference-context":context,
                                "predict":predict},code_sha256=CODE)
        return plan,resolved,executor

    def test_manifest_roundtrip_retry_history_index_and_orphans(self):
        plan,resolved,executor=self.run_inference(fail=True)
        first=executor.submit(plan,resolved)
        self.assertEqual(first.record.status,"failed")
        manifest1=self.store.publish_run(plan,first.record)
        self.assertEqual(manifest1.status,"failed")
        _,_,retry_executor=self.run_inference()
        second=retry_executor.retry(plan,resolved,after_attempt=1)
        self.assertEqual(second.record.status,"succeeded")
        manifest2=self.store.publish_run(plan,second.record)
        self.assertEqual(manifest2.attempt,2)
        self.assertEqual(self.store.read_manifest(second.record.run_id),manifest2)
        self.assertEqual(self.store.read_manifest(first.record.run_id,1),manifest1)
        self.assertEqual(self.store.publish_run(plan,second.record),manifest2)
        self.assertEqual(len(manifest2.datasets),1)
        self.assertEqual(manifest2.record.code_sha256,CODE)
        self.assertEqual(manifest2.spec_sha256,plan.spec.fingerprint())
        self.assertNotIn("private bearer password",canonical(manifest2).decode())
        # Unreferenced content and temporary files never enter the rebuilt index.
        self.store.put("feature_batch",{"orphan":True})
        (self.store.runs/second.record.run_id/".pending-abandoned").write_text("partial")
        index=self.store.rebuild_index()
        self.assertEqual(len(index),1)
        self.assertEqual(index[0].attempt,2)
        self.assertEqual(index[0].status,"succeeded")
        path=self.store.runs/second.record.run_id/"2.json"
        path.write_bytes(path.read_bytes()+b"x")
        with self.assertRaises(ArtifactError):
            self.store.rebuild_index()

    def test_manifest_rejects_forged_stage_prefix_port_and_load(self):
        plan,resolved,executor=self.run_inference()
        execution=executor.submit(plan,resolved)
        record=execution.record
        manifest=self.store.publish_run(plan,record)
        attempt=record.latest_attempt
        short=replace(record,attempts=(replace(attempt,stages=attempt.stages[:1]),))
        wrong_stage=replace(record,attempts=(replace(attempt,stages=(replace(attempt.stages[0],
                             stage_id="root.unrelated"),)+attempt.stages[1:]),))
        wrong_port=replace(record,attempts=(replace(attempt,stages=(replace(attempt.stages[0],
                            outputs=(replace(attempt.stages[0].outputs[0],port="unexpected"),)),)+attempt.stages[1:]),))
        for forged in (short,wrong_stage,wrong_port):
            with self.subTest(forged=forged),self.assertRaises(ArtifactError):
                self.store.publish_run(plan,forged)
        # Even a self-checksummed, directly forged manifest with matching
        # truncated executor references fails semantic DAG validation on read.
        forged_manifest=replace(manifest,record=short,
            outputs=tuple(output for output in manifest.outputs if output.stage_id==attempt.stages[0].stage_id))
        payload=plain(forged_manifest)
        envelope={"payload":payload,"sha256":sha256(canonical(payload)).hexdigest()}
        path=self.store.runs/record.run_id/"1.json"
        path.write_bytes(canonical(envelope))
        with self.assertRaisesRegex(ArtifactError,"prefix/full workflow"):
            self.store.read_manifest(record.run_id)

    def test_manifest_rejects_swapped_valid_metric_sources_publish_and_load(self):
        prediction=self.store.put("predictions",self.predictions())
        different=self.store.put("predictions",replace(self.predictions(),records=(
            replace(self.predictions().records[0],value=.9),self.predictions().records[1])))
        labels=self.store.put("settled_labels",self.labels())
        cohort=(CohortRecord(ASSET,D,D+DAY),CohortRecord(ASSET,D+DAY,D+2*DAY,"pending","label unsettled"))
        metric=MetricEvidence("forecast",cohort,(MetricRecord("mae",.05,"log return","lower",1),),
                              (prediction,labels),"utc_daily",TASK)
        good=self.store.put("metrics",metric)
        wrong=self.store.put("metrics",replace(metric,sources=(different,labels)))
        evaluator=ComponentRef("evaluator","reference/return-errors","0.1.0")
        plan=compile_plan(spec(EvaluatePlan((evaluator,),"forecast","predictions","labels",PLAN_TASK)),self.registry)
        inputs={"external:predictions:predictions":self.store.artifact_value(prediction),
                "external:settled_labels:labels":self.store.artifact_value(labels)}
        executor=LocalExecutor(self.lifecycle,self.registry,
            {"evaluate":lambda s,v,c:{"result":self.store.artifact_value(good)}},code_sha256=CODE)
        record=executor.submit(plan,inputs).record
        manifest=self.store.publish_run(plan,record)
        attempt=record.latest_attempt
        wrong_record=replace(record,attempts=(replace(attempt,stages=(replace(attempt.stages[0],
                        outputs=(OutputRef("result","metrics",wrong.digest),)),)),))
        with self.assertRaisesRegex(ArtifactError,"Metric source digests"):
            self.store.publish_run(plan,wrong_record)
        forged=replace(manifest,record=wrong_record,outputs=(replace(manifest.outputs[0],artifact=wrong),))
        payload=plain(forged)
        (self.store.runs/record.run_id/"1.json").write_bytes(canonical({
            "payload":payload,"sha256":sha256(canonical(payload)).hexdigest()}))
        with self.assertRaisesRegex(ArtifactError,"Metric source digests"):
            self.store.read_manifest(record.run_id)

    def test_dataset_provenance_provider_cannot_differ_from_plan(self):
        plan,resolved,executor=self.run_inference()
        key=next(iter(resolved))
        original=self.store.read_record(self.store.resolve("dataset_binding",resolved[key].digest))
        wrong=replace(original,snapshots=(replace(original.snapshots[0],
                      provider_id="finthesis/legacy-btc-cache"),))
        ref=self.store.put("dataset_binding",wrong)
        execution=executor.submit(plan,{key:self.store.artifact_value(ref)})
        self.assertEqual(execution.record.status,"succeeded")
        with self.assertRaisesRegex(ArtifactError,"Dataset provenance differs"):
            self.store.publish_run(plan,execution.record)

    def test_checkpoint_provenance_and_fit_cutoff_recorded(self):
        plan=compile_plan(spec(TrainPlan(DATA,PLAN_TASK,MEAN)),self.registry)
        binding=self.binding(plan)
        resolved={plan.required_input_digests()[0]:self.store.artifact_value(binding)}
        def stored(kind,payload): return {"result":self.store.artifact_value(self.store.put(kind,payload))}
        def fit(stage,values,context):
            return stored("checkpoint",CheckpointRecord("historical-mean-json","1",MEAN.id,MEAN.version,
                          {},TASK,D+DAY,"8"*64,("2"*64,),plan.spec.fingerprint(),plan.fingerprint(),
                          CODE,{"means":{ASSET:.1}}))
        executor=LocalExecutor(self.lifecycle,self.registry,{
            "bind-data":lambda s,v,c:{"result":c.resolved_dataset},
            "prepare-features":lambda s,v,c:stored("feature_batch",{"rows":[1]}),
            "settle-labels":lambda s,v,c:stored("settled_labels",self.labels()),
            "fit-model":fit},code_sha256=CODE)
        result=executor.submit(plan,resolved)
        self.assertEqual(result.record.status,"succeeded",result.error)
        manifest=self.store.publish_run(plan,result.record)
        self.assertEqual(manifest.fit_cutoffs,((1,"root.fit-model",(D+DAY).isoformat().replace("+00:00","Z")),))
        checkpoint=next(item.artifact for item in manifest.outputs if item.artifact.kind=="checkpoint")
        self.assertEqual(self.store.read_record(checkpoint).state,{"means":{ASSET:.1}})
        self.assertEqual(self.store.read_manifest(result.record.run_id),manifest)


if __name__=="__main__":
    unittest.main()
