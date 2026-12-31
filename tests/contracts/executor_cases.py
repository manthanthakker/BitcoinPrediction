"""Local lifecycle fixtures; trusted toy handlers only, no external I/O."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import tempfile
from threading import Event, Thread
import unittest

from finthesis.core.catalog import builtin_registry
from finthesis.core.research_spec import (
    BenchmarkPlan, Budget, ComponentRef, DataPlan, EvaluatePlan, InferPlan,
    ResearchSpec, TaskPlan, TimeRange,
)
from finthesis.core.validation import ValidationPolicy
from finthesis.engine.runtime.executor import (
    ArtifactValue, BudgetExceeded, Cancelled, ExecutionError, LocalExecutor, LocalRunStore, RunBusy, TimedOut,
)
from finthesis.engine.runtime.planner import compile_plan

START = datetime(2024,1,1,tzinfo=timezone.utc)
END = START + timedelta(days=10)
SHA = "a" * 64
VERSION = "0.1.0"


def ref(kind,id,params=None):
    return ComponentRef(kind,id,VERSION,params or {})


def spec(plan, budget=Budget(10,1,0,False),seed=42):
    return ResearchSpec(END,"UTC","utc_daily",seed,budget,plan)


DATA = DataPlan(ref("dataset","finthesis/synthetic-bars"),TimeRange(START,END),("BTC-USD",),())
TASK = TaskPlan(ref("task","finthesis/log-return"),1,"utc_day","close")
MODEL = ref("model","finthesis/persistence")
EVALUATE = EvaluatePlan((ref("evaluator","reference/return-errors"),),"forecast","p","y",TASK)


def artifact(kind,digest=SHA,value=None):
    return ArtifactValue(kind,digest,value)


def inference_plan(budget=Budget(10,1,0,False)):
    return compile_plan(spec(InferPlan(DATA,TASK,MODEL,"offline"),budget),builtin_registry())


def inputs(plan):
    resolved = {}
    for stage in plan.stages:
        if stage.kind=="bind-data":
            resolved[f"dataset:{stage.id}"]=artifact("dataset_binding",value="bound")
        for binding in stage.inputs:
            if binding.digest_key:
                resolved[binding.digest_key]=artifact(binding.port.kind,value=binding.port.name)
    return resolved


class Clock:
    def __init__(self): self.at=0.0
    def __call__(self): return self.at


def handlers():
    def bind(stage,values,context):
        assert not values
        assert len(context.code_sha256)==64
        return {"result":context.resolved_dataset}

    def inference(stage,values,context):
        assert values["dataset"].value=="bound"
        assert context.dataset_binding_digest==values["dataset"].digest
        assert context.resolved_dataset is None
        return {"result":artifact("inference_context","b"*64,"context")}

    def predict(stage,values,context):
        assert values["context"].value=="context"
        assert context.dataset_binding_digest is not None
        assert context.resolved_dataset is None
        return {"result":artifact("predictions","c"*64,"prediction")}

    return {"bind-data":bind,"inference-context":inference,"predict":predict}


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store=LocalRunStore(Path(self.temp.name))
        self.registry=builtin_registry()

    def executor(self, stage_handlers=None, **kwargs):
        return LocalExecutor(self.store,self.registry,handlers() if stage_handlers is None else stage_handlers,
                             code_sha256=kwargs.pop("code_sha256","1"*64),**kwargs)

    def test_submit_lifecycle_persists_stage_outputs_and_duplicate_no_rerun(self):
        plan=inference_plan()
        called=[]
        wrapped=handlers()
        for kind, handler in tuple(wrapped.items()):
            def record(stage, values, context, handler=handler):
                called.append(stage.id)
                self.assertEqual(context.code_sha256,"1"*64)
                return handler(stage,values,context)
            wrapped[kind]=record
        executor=self.executor(wrapped)
        result=executor.submit(plan,inputs(plan))
        self.assertEqual(result.record.status,"succeeded")
        self.assertEqual([transition.status for transition in result.record.latest_attempt.transitions],
                         ["queued","running","succeeded"])
        self.assertEqual(called,[stage.id for stage in plan.stages])
        self.assertEqual(result.outputs[("root.predict","result")].value,"prediction")
        self.assertEqual(result.record.latest_attempt.stages[-1].outputs[0].digest,"c"*64)
        self.assertEqual(self.store.read(result.record.run_id),result.record)
        # New process-facing store instance can recover the record.
        second=LocalExecutor(LocalRunStore(self.temp.name), self.registry, {},
                            code_sha256="1"*64).submit(plan,inputs(plan))
        self.assertTrue(second.reused)
        self.assertEqual(second.record,result.record)
        self.assertEqual(dict(second.outputs),{})
        self.assertEqual(len(called),3)

    def test_resolved_input_and_code_identity_change_run(self):
        plan=inference_plan()
        executor=self.executor()
        original=executor.submit(plan,inputs(plan))
        changed={key:replace(value,digest="f"*64) for key,value in inputs(plan).items()}
        other=executor.submit(plan,changed)
        different_code=self.executor(code_sha256="2"*64).submit(plan,inputs(plan))
        self.assertEqual(len({original.record.run_id,other.record.run_id,different_code.record.run_id}),3)
        for malformed in ({}, {key:artifact("predictions") for key in inputs(plan)}):
            with self.assertRaises(ExecutionError):
                executor.submit(plan,malformed)
        with self.assertRaises(ExecutionError):
            self.store.read("../escape")

    def test_failure_preserved_and_explicit_retry_idempotent(self):
        plan=inference_plan()
        calls=[]
        broken=handlers()
        def fail(stage,values,context):
            calls.append(stage.id)
            raise RuntimeError("secret-token-do-not-persist")
        broken["predict"]=fail
        result=self.executor(broken).submit(plan,inputs(plan))
        self.assertEqual(result.record.status,"failed")
        self.assertEqual(result.record.latest_attempt.failure.error_type,"RuntimeError")
        self.assertIsInstance(result.error,RuntimeError)
        self.assertEqual(result.record.latest_attempt.stages[-1].status,"failed")
        raw=(Path(self.temp.name)/result.record.run_id/"run.json").read_text()
        self.assertNotIn("secret-token",raw)
        self.assertTrue(self.executor().submit(plan,inputs(plan)).reused)
        retry=self.executor().retry(plan,inputs(plan),after_attempt=1)
        self.assertEqual(retry.record.run_id,result.record.run_id)
        self.assertEqual(retry.record.status,"succeeded")
        self.assertEqual(len(retry.record.attempts),2)
        self.assertEqual(retry.record.attempts[0],result.record.attempts[0])
        repeated=self.executor().retry(plan,inputs(plan),after_attempt=1)
        self.assertTrue(repeated.reused)
        self.assertEqual(len(repeated.record.attempts),2)
        with self.assertRaises(ExecutionError):
            self.executor().retry(plan,inputs(plan),after_attempt=2)

    def test_output_port_kind_and_bound_dataset_mismatch(self):
        plan=inference_plan()
        for replacement in (
            lambda stage,values,ctx: {"bad":artifact("dataset_binding")},
            lambda stage,values,ctx: {"result":artifact("predictions")},
            lambda stage,values,ctx: {"result":artifact("dataset_binding","d"*64)},
        ):
            wrapped=handlers()
            wrapped["bind-data"]=replacement
            changed={key:replace(value,digest=str(i+1)*64) for i,(key,value) in enumerate(inputs(plan).items())}
            # Use a different code identity for each handler setup.
            identity=str(len(list(Path(self.temp.name).iterdir()))+3)*64
            result=self.executor(wrapped,code_sha256=identity).submit(plan,changed)
            self.assertEqual(result.record.status,"failed")
            self.assertEqual(len(result.record.latest_attempt.stages),1)
            self.assertEqual(result.record.latest_attempt.stages[0].outputs,())

    def test_timeout_and_cooperative_budget(self):
        clock=Clock()
        wrapped=handlers()
        def slow(stage,values,context):
            clock.at=10.0
            return {"result":artifact("inference_context")}
        wrapped["inference-context"]=slow
        plan=inference_plan()
        result=self.executor(wrapped,clock=clock).submit(plan,inputs(plan))
        self.assertEqual(result.record.status,"failed")
        self.assertIsInstance(result.error,TimedOut)
        self.assertEqual(result.record.latest_attempt.failure.code,"timeout")
        self.assertEqual(len(result.record.latest_attempt.stages),2)
        self.assertEqual(result.record.latest_attempt.stages[-1].outputs,())

        plan=inference_plan(Budget(10,1,5,False))
        wrapped=handlers()
        def charge(stage,values,context):
            context.charge(3)
            persisted=self.store.read(context.run_id)
            self.assertEqual(persisted.latest_attempt.charged_cents,3)
            context.charge(3) # preflight failure, not silently charged
            return {"result":artifact("predictions")}
        wrapped["predict"]=charge
        result=self.executor(wrapped).submit(plan,inputs(plan))
        self.assertIsInstance(result.error,BudgetExceeded)
        self.assertEqual(result.record.latest_attempt.charged_cents,3)
        self.assertEqual(result.record.latest_attempt.failure.code,"budget_exceeded")

    def test_cancellation_marker_and_retry_attempt_scope(self):
        plan=inference_plan()
        wrapped=handlers()
        def cancel(stage,values,context):
            self.executor().cancel(context.run_id,attempt=context.attempt)
            context.check()
        wrapped["inference-context"]=cancel
        result=self.executor(wrapped).submit(plan,inputs(plan))
        self.assertIsInstance(result.error,Cancelled)
        self.assertEqual(result.record.status,"cancelled")
        self.assertEqual(result.record.latest_attempt.stages[-1].status,"cancelled")
        self.assertEqual(len(result.record.latest_attempt.stages),2)
        retry=self.executor().retry(plan,inputs(plan),after_attempt=1)
        self.assertEqual(retry.record.status,"succeeded")
        self.assertEqual(retry.record.attempts[0].status,"cancelled")

    def test_concurrent_duplicate_does_not_execute(self):
        plan=inference_plan()
        entered,release=Event(),Event()
        wrapped=handlers()
        def block(stage,values,context):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test wait exhausted")
            return {"result":context.resolved_dataset}
        wrapped["bind-data"]=block
        results=[]
        thread=Thread(target=lambda:results.append(self.executor(wrapped).submit(plan,inputs(plan))))
        thread.start()
        try:
            self.assertTrue(entered.wait(5))
            duplicate=self.executor({}).submit(plan,inputs(plan))
            self.assertTrue(duplicate.reused)
            self.assertEqual(duplicate.record.status,"running")
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(results[0].record.status,"succeeded")
        self.assertEqual(len(results[0].record.attempts),1)

    def test_queued_cancel_and_abandoned_claim_fail_closed(self):
        class CancelOnQueue(LocalRunStore):
            def save(self, record):
                super().save(record)
                if record.status=="queued":
                    self.request_cancel(record.run_id,record.latest_attempt.number)
        plan=inference_plan()
        store=CancelOnQueue(self.temp.name)
        executor=LocalExecutor(store,self.registry,{},code_sha256="1"*64)
        cancelled=executor.submit(plan,inputs(plan))
        self.assertEqual(cancelled.record.status,"cancelled")
        self.assertEqual([t.status for t in cancelled.record.latest_attempt.transitions],["queued","cancelled"])
        self.assertEqual(cancelled.record.latest_attempt.stages,())
        resolved=inputs(plan)
        run_id=plan.idempotency_key({key:value.digest for key,value in resolved.items()},code_sha256="2"*64)
        with self.store.claim(run_id):
            with self.assertRaises(RunBusy):
                self.executor(code_sha256="2"*64).submit(plan,resolved)
        self.assertIsNone(self.store.read(run_id))

    def test_external_artifacts_and_scope_budget(self):
        plan=compile_plan(spec(EVALUATE),self.registry)
        def evaluate(stage,values,context):
            self.assertEqual(set(values),{"predictions","labels"})
            self.assertEqual(values["predictions"].value,"predictions")
            self.assertFalse(context.network_authorized)
            self.assertIsNone(context.dataset_binding_digest)
            return {"result":artifact("metrics")}
        result=self.executor({"evaluate":evaluate}).submit(plan,inputs(plan))
        self.assertEqual(result.record.status,"succeeded")

        # Individual arm limits apply even when there is time remaining globally.
        a=spec(EVALUATE,Budget(1,1,0,False),seed=1)
        b=spec(EVALUATE,Budget(1,1,0,False),seed=2)
        benchmark=compile_plan(spec(BenchmarkPlan((a,b),a.fingerprint()),Budget(10,1,0,False)),self.registry)
        clock=Clock()
        def delay(stage,values,context):
            clock.at=1.0
            return {"result":artifact("metrics")}
        failed=self.executor({"evaluate":delay},clock=clock).submit(benchmark,inputs(benchmark))
        self.assertIsInstance(failed.error,TimedOut)
        self.assertEqual(len(failed.record.latest_attempt.stages),1)

    def test_retry_cost_and_elapsed_are_cumulative(self):
        plan=inference_plan(Budget(10,1,5,False))
        clock=Clock()
        first=handlers()
        def fail(stage,values,context):
            context.charge(3)
            clock.at=6
            raise RuntimeError("first attempt")
        first["predict"]=fail
        failed=self.executor(first,clock=clock).submit(plan,inputs(plan))
        self.assertEqual(failed.record.total_charged_cents,3)
        self.assertEqual(failed.record.total_elapsed_seconds,6)
        self.assertEqual(failed.record.latest_attempt.scope_usage[0].charged_cents,3)
        second=handlers()
        def charge(stage,values,context):
            context.charge(3)
            return {"result":artifact("predictions")}
        second["predict"]=charge
        retry=self.executor(second,clock=clock).retry(plan,inputs(plan),after_attempt=1)
        self.assertIsInstance(retry.error,BudgetExceeded)
        self.assertEqual(retry.record.total_charged_cents,3)
        self.assertEqual(retry.record.attempts[1].charged_cents,0)
        third=handlers()
        def time(stage,values,context):
            clock.at=10
            context.check()
            return {"result":artifact("predictions")}
        third["predict"]=time
        timeout=self.executor(third,clock=clock).retry(plan,inputs(plan),after_attempt=2)
        self.assertIsInstance(timeout.error,TimedOut)
        self.assertEqual(timeout.record.total_elapsed_seconds,10)
        self.assertEqual(timeout.record.attempts[0],failed.record.attempts[0])
        called=[]
        def should_not_run(stage,values,context):
            called.append(stage.id)
            return {"result":context.resolved_dataset}
        exhausted=self.executor({"bind-data":should_not_run},clock=clock).retry(plan,inputs(plan),after_attempt=3)
        self.assertIsInstance(exhausted.error,TimedOut)
        self.assertEqual(exhausted.record.latest_attempt.stages,())
        self.assertEqual(called,[])

    def test_retry_scope_budget_not_reset_and_concurrent_retry_idempotent(self):
        a=spec(EVALUATE,Budget(1,1,4,False),seed=1)
        b=spec(EVALUATE,Budget(1,1,4,False),seed=2)
        plan=compile_plan(spec(BenchmarkPlan((a,b),a.fingerprint()),Budget(10,1,10,False)),self.registry)
        clock=Clock()
        def fail(stage,values,ctx):
            ctx.charge(3)
            clock.at=.5
            raise RuntimeError("arm failure")
        first=self.executor({"evaluate":fail},clock=clock).submit(plan,inputs(plan))
        self.assertEqual(first.record.latest_attempt.scope_usage[0].scope,"arm-000")
        entered,release=Event(),Event()
        results=[]
        def blocked(stage,values,ctx):
            entered.set()
            self.assertTrue(release.wait(5))
            ctx.charge(2) # remaining arm budget only one cent
            return {"result":artifact("metrics")}
        thread=Thread(target=lambda:results.append(self.executor({"evaluate":blocked},clock=clock)
                        .retry(plan,inputs(plan),after_attempt=1)))
        thread.start()
        try:
            self.assertTrue(entered.wait(5))
            duplicate=self.executor({},clock=clock).retry(plan,inputs(plan),after_attempt=1)
            self.assertTrue(duplicate.reused)
            self.assertEqual(duplicate.record.latest_attempt.number,2)
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(results[0].error,BudgetExceeded)
        self.assertEqual(results[0].record.total_charged_cents,3)
        def time(stage,values,ctx):
            clock.at=1.0
            ctx.check() # cumulative arm time one second, parent has nine left
            return {"result":artifact("metrics")}
        exhausted=self.executor({"evaluate":time},clock=clock).retry(plan,inputs(plan),after_attempt=2)
        self.assertIsInstance(exhausted.error,TimedOut)
        self.assertEqual(exhausted.record.total_elapsed_seconds,1.0)

    def test_corrupt_persisted_lifecycle_or_usage_rejected(self):
        plan=inference_plan()
        record=self.executor().submit(plan,inputs(plan)).record
        path=Path(self.temp.name)/record.run_id/"run.json"
        for corrupt in ("stage_status","stage_elapsed","attempt_elapsed","scope_elapsed","scope_charges","transition"):
            payload=json.loads(json.dumps(record.to_dict()))
            attempt=payload["attempts"][0]
            if corrupt=="stage_status": attempt["stages"][0]["status"]="queued"
            if corrupt=="stage_elapsed": attempt["stages"][0]["elapsed_seconds"]=-1
            if corrupt=="attempt_elapsed": attempt["elapsed_seconds"]=-1
            if corrupt=="scope_elapsed": attempt["scope_usage"][0]["elapsed_seconds"]=10**6
            if corrupt=="scope_charges": attempt["scope_usage"][0]["charged_cents"]=1
            if corrupt=="transition": attempt["transitions"][0]["status"]="succeeded"
            path.write_text(json.dumps(payload),encoding="utf-8")
            with self.subTest(corrupt=corrupt),self.assertRaises(ExecutionError):
                self.store.read(record.run_id)
        path.write_text("{bad",encoding="utf-8")
        with self.assertRaises(ExecutionError):
            self.store.read(record.run_id)

    def test_trusted_registry_and_runtime_network_permission(self):
        from finthesis.core.contracts import ComponentManifest
        from finthesis.core.registry import Compatibility, ComponentDescriptor, ResourceHints
        custom=ComponentDescriptor(ComponentManifest("test/online","dataset","0.1.0","Test","MIT",
                    network_required=True),"not_real:Provider",resources=ResourceHints(local_files_required=True),
                    compatibility=Compatibility(provided_fields=("close",),data_license="MIT",calendars=("utc_daily",)))
        self.registry.register(custom)
        data=replace(DATA,dataset=ref("dataset","test/online"))
        plan=compile_plan(spec(InferPlan(data,TASK,MODEL,"live"),Budget(10,1,0,True)),self.registry)
        with self.assertRaisesRegex(ExecutionError,"permission"):
            self.executor().submit(plan,inputs(plan))
        with self.assertRaises(ValueError):
            self.executor(allow_network=True,policy=ValidationPolicy(allow_local_files=False)).submit(plan,inputs(plan))
        result=self.executor(allow_network=True).submit(plan,inputs(plan))
        self.assertEqual(result.record.status,"succeeded")
        unrelated=LocalExecutor(self.store,builtin_registry(),{},code_sha256="1"*64)
        with self.assertRaises(LookupError):
            unrelated.submit(plan,inputs(plan))


if __name__=="__main__":
    unittest.main()
