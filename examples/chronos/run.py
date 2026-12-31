"""Matched synthetic reference example; no market claims or automatic downloads.

Use --mock for a deterministic fixture, not a neural-model experiment.
Use --checkpoint-path with the exact local hash-verified Chronos-2-Synth files
and requirements-chronos2.txt for a bounded CPU-only smoke experiment.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from hashlib import sha256
from pathlib import Path

from finthesis.components.datasets.local import SyntheticBars
from finthesis.components.evaluators.reference import ReturnErrors
from finthesis.components.models.baselines import Persistence
from finthesis.components.models.chronos import Chronos2LoRA, Chronos2LoRACodec, Chronos2ZeroShot, REVISION
from finthesis.components.models.random_forest import RandomForest
from finthesis.components.tasks.returns import LogReturnTask
from finthesis.core.catalog import builtin_registry
from finthesis.core.contracts import PredictionBatch
from finthesis.core.research_spec import Budget, ComponentRef, DataPlan, InferPlan, ResearchSpec, TaskPlan, TimeRange, TrainPlan
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.runtime.executor import LocalExecutor, LocalRunStore
from finthesis.engine.runtime.planner import compile_plan
from finthesis.engine.training.handlers import ForecastHandlers, persist_forecast_binding, reference_component
from finthesis.engine.training.materialize import ForecastOrigin, ForecastPolicy, materialize_origins, resolve_forecast_data, settled_labels
from finthesis.engine.training.splits import FoldWindow, SplitSchedule, prepare_splits
from examples.chronos.mock_backend import FixtureMockBackend
from examples.train_infer.run import code_identity


def run_example(output_dir, *, mock=False, checkpoint_path=None, steps=1, include_tree=True):
    if mock == bool(checkpoint_path):
        raise ValueError("Choose exactly one of mock or explicit local checkpoint path")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    start = datetime(2024,1,2,tzinfo=timezone.utc)
    def day(i):
        return start+timedelta(days=i)
    def ref(kind, identity, params=None):
        return ComponentRef(kind, identity, "0.1.0", params or {})
    asset = "BTC-USD"
    data = DataPlan(ref("dataset","finthesis/synthetic-bars"),TimeRange(day(0),day(84)),(asset,),())
    task = TaskPlan(ref("task","finthesis/log-return"),1,"utc_day","close")
    budget = Budget(600,1,0,False)
    schedule=SplitSchedule(FoldWindow(day(20),day(50)),FoldWindow(day(50),day(58)),
                           FoldWindow(day(58),day(66)),FoldWindow(day(66),day(75)),day(84))
    train_policy=ForecastPolicy(tuple(ForecastOrigin(day(i),day(i)) for i in range(20,75)),
                                "utc_daily",split=schedule)
    infer_policy=ForecastPolicy(tuple(ForecastOrigin(day(i),day(i)) for i in range(66,75)),"utc_daily")
    bound=resolve_forecast_data(SyntheticBars(),data,task,LogReturnTask(),day(84),train_policy)
    bundle=prepare_splits(schedule,bound.definition,materialize_origins(bound,()),settled_labels(bound,LogReturnTask()))
    registry=builtin_registry()
    store=ArtifactStore(output_dir/"artifacts")
    code=sha256(code_identity().encode()+Path(__file__).read_bytes()+Path(__file__).with_name("mock_backend.py").read_bytes()).hexdigest()
    backend=FixtureMockBackend() if mock else None
    def resolver(component):
        if component.id in ("finthesis/chronos2-zero-shot","finthesis/chronos2-lora"):
            cls=Chronos2ZeroShot if component.id.endswith("zero-shot") else Chronos2LoRA
            return cls(**component.parameters, backend=backend)
        return reference_component(component)
    handlers=ForecastHandlers(store,code_sha256=code,resolve_component=resolver,registry=registry)
    executor=LocalExecutor(LocalRunStore(output_dir/"runtime"),registry,handlers.handlers(),code_sha256=code)
    key="dataset:root.bind-data"
    shared={"checkpoint_path": "fixture-mock-only" if mock else str(checkpoint_path), "context_length":16}
    zero=ref("model","finthesis/chronos2-zero-shot",shared)
    lora=ref("model","finthesis/chronos2-lora",{**shared,"steps":steps})
    def run(leaf, policy, external=None):
        plan=compile_plan(ResearchSpec(day(84),"UTC","utc_daily",42,budget,leaf),registry)
        normalized=plan.spec.plan
        frozen=resolve_forecast_data(SyntheticBars(),normalized.data,normalized.task,LogReturnTask(),day(84),policy)
        binding=persist_forecast_binding(store,frozen,key)
        result=executor.submit(plan,{key:store.artifact_value(binding),**(external or {})})
        if result.record.status!="succeeded":
            raise RuntimeError(f"Reference {type(leaf).__name__} failed: {result.record.status}")
        store.publish_run(plan,result.record)
        return result
    trained=run(TrainPlan(data,task,lora),train_policy)
    checkpoint=store.resolve("checkpoint",trained.outputs[("root.fit-model","result")].digest)
    results={}
    def compare(name,predictions,status):
        evidence=bundle.evaluation.evaluate("test",predictions)
        if evidence.pending:
            raise ValueError("Unsettled reference cohort")
        results[name]={"status":status,"count":len(predictions.rows),
                       "metrics":dict(ReturnErrors().evaluate(evidence.context).values)}
    compare("persistence",PredictionBatch(tuple(row for ctx in bundle.inputs.test
                  for row in Persistence().predict(None,ctx).rows)),"reference")
    if include_tree:
        tree=RandomForest(("close",),seed=42)
        state=tree.fit(bundle.inputs.training)
        compare("random_forest",PredictionBatch(tuple(row for ctx in bundle.inputs.test
                      for row in tree.predict(state,ctx).rows)),"reference")
    for model, ckpt in ((zero,None),(lora,checkpoint)):
        result=run(InferPlan(data,task,model,"offline",ckpt.digest if ckpt else None),infer_policy,
                   {f"external:checkpoint:{ckpt.digest}":store.artifact_value(ckpt)} if ckpt else None)
        evidence=store.read_record(store.resolve("predictions",result.outputs[("root.predict","result")].digest))
        if any(record.status!="ok" for record in evidence.records):
            raise RuntimeError("Unsuccessful reference forecast; inspect typed status artifacts")
        from finthesis.core.contracts import Prediction
        predictions=PredictionBatch(tuple(Prediction(record.asset,record.origin_at,record.target_end,record.value)
                                          for record in evidence.records))
        compare(model.id,predictions,"fixture-mock-not-chronos" if mock else "local-cpu-smoke-only")
    report={"dataset":"synthetic BTC-like fixture, not historical market performance",
            "base_revision":REVISION,"mock":mock,"checkpoint_digest":checkpoint.digest,
            "comparisons":results}
    (output_dir/"comparison.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,indent=2,sort_keys=True))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock",action="store_true")
    mode.add_argument("--checkpoint-path")
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=1)
    parser.add_argument("--skip-tree",action="store_true",help="skip optional scikit-learn baseline")
    args=parser.parse_args()
    run_example(args.output_dir,mock=args.mock,checkpoint_path=args.checkpoint_path,
                steps=args.steps,include_tree=not args.skip_tree)

if __name__=="__main__":
    main()
