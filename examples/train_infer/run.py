"""Run: PYTHONPATH=src python -m examples.train_infer.run --output-dir out

Train HistoricalMean on purged synthetic BTC-like returns and restore its JSON
checkpoint for label-free historical inference. No network or real market data.
"""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import sys

from finthesis.components.datasets.local import SyntheticBars
from finthesis.components.tasks.returns import LogReturnTask
from finthesis.core.catalog import builtin_registry
from finthesis.core.research_spec import Budget, ComponentRef, DataPlan, InferPlan, ResearchSpec, TaskPlan, TimeRange, TrainPlan
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.runtime.executor import LocalExecutor, LocalRunStore
from finthesis.engine.runtime.planner import compile_plan
from finthesis.engine.training.handlers import ForecastHandlers, persist_forecast_binding
from finthesis.engine.training.materialize import ForecastOrigin, ForecastPolicy, resolve_forecast_data
from finthesis.engine.training.splits import FoldWindow, SplitSchedule


def code_identity() -> str:
    """Hash exact local framework/example source plus executing Python version."""
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "src" / "finthesis").rglob("*.py")) + [Path(__file__).resolve()]
    digest = sha256(sys.version.encode())
    for path in paths:
        name, body = str(path.relative_to(root)).encode(), path.read_bytes()
        digest.update(len(name).to_bytes(8, "big") + name + len(body).to_bytes(8, "big") + body)
    return digest.hexdigest()


def run_example(output_dir: Path):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Example output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    start = datetime(2024, 1, 2, tzinfo=timezone.utc)

    def day(i):
        return start + timedelta(days=i)

    def ref(kind, identifier, params=None):
        return ComponentRef(kind, identifier, "0.1.0", params or {})

    data = DataPlan(ref("dataset", "finthesis/synthetic-bars"), TimeRange(start, day(50)), ("BTC-USD",),
                    (ref("feature", "technical/sma", {"window": 3}),))
    task = TaskPlan(ref("task", "finthesis/log-return"), 1, "utc_day", "close")
    model = ref("model", "finthesis/historical-mean")
    budget = Budget(60, 1, 0, False)
    split = SplitSchedule(FoldWindow(day(5), day(20)), FoldWindow(day(20), day(27)),
                          FoldWindow(day(27), day(34)), FoldWindow(day(34), day(42)), day(50))
    train_policy = ForecastPolicy(tuple(ForecastOrigin(day(i), day(i)) for i in range(5, 42)),
                                  "utc_daily", split=split, standardize_fields=("close",))
    infer_policy = ForecastPolicy(tuple(ForecastOrigin(day(i), day(i)) for i in (35, 40)), "utc_daily")
    registry = builtin_registry()
    artifacts = ArtifactStore(output_dir / "artifacts")
    code = code_identity()
    handlers = ForecastHandlers(artifacts, code_sha256=code)
    executor = LocalExecutor(LocalRunStore(output_dir / "runtime"), registry, handlers.handlers(), code_sha256=code)
    key = "dataset:root.bind-data"

    def execute(plan, policy, external=None):
        leaf = plan.spec.plan
        bound = resolve_forecast_data(SyntheticBars(), leaf.data, leaf.task, LogReturnTask(), day(50), policy)
        ref_ = persist_forecast_binding(artifacts, bound, key)
        resolved = {key: artifacts.artifact_value(ref_), **(external or {})}
        result = executor.submit(plan, resolved)
        if result.record.status != "succeeded":
            raise RuntimeError(f"Reference run failed: {result.record.status}")
        artifacts.publish_run(plan, result.record)
        return result

    train_plan = compile_plan(ResearchSpec(day(50), "UTC", "utc_daily", 42, budget,
                                          TrainPlan(data, task, model)), registry)
    train = execute(train_plan, train_policy)
    checkpoint = artifacts.resolve("checkpoint", train.outputs[("root.fit-model", "result")].digest)
    infer_plan = compile_plan(ResearchSpec(day(50), "UTC", "utc_daily", 42, budget,
                                          InferPlan(data, task, model, "offline", checkpoint.digest)), registry)
    infer = execute(infer_plan, infer_policy,
                    {f"external:checkpoint:{checkpoint.digest}": artifacts.artifact_value(checkpoint)})
    predictions = artifacts.read_record(artifacts.resolve("predictions", infer.outputs[("root.predict", "result")].digest))
    print("Synthetic BTC-like fixture only (not historical performance).")
    print("Training run:", train.record.run_id)
    print("Inference run:", infer.record.run_id)
    for record in predictions.records:
        print(record.asset, record.origin_at.isoformat(), record.target_end.isoformat(), record.value)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run_example(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
