"""Compile validated research intent into a deterministic, immutable stage DAG.

Compilation is metadata-only: no provider fetch, model fit, entry-point import,
file read, or resource allocation. A dataset binding specifies the request;
the executor must resolve actual snapshot identity before input-bound reuse.
"""

from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
from typing import Any, Literal, Mapping

from ...core.registry import Registry
from ...core.research_spec import (
    BacktestPlan, BenchmarkPlan, ComponentRef, EvaluatePlan, HypothesisPlan,
    InferPlan, ResearchSpec, TrainPlan,
)
from ...core.validation import ValidationPolicy, validate
from ..backtest.accounting import AccountingConfig
from ..backtest.metrics import Annualization, valuation_sessions
from ..backtest.replay import ReplayConfig

PLAN_VERSION = 1
ArtifactKind = Literal[
    "dataset_binding", "feature_batch", "settled_labels", "checkpoint",
    "inference_context", "predictions", "scheduled_intents", "open_quotes",
    "close_marks", "corporate_actions", "equity_ledger", "metrics",
    "comparison", "benchmark_collection", "hypothesis_report",
]
StageKind = Literal[
    "bind-data", "prepare-features", "settle-labels", "fit-model",
    "inference-context", "predict", "replay-intents", "simulate-accounting",
    "portfolio-metrics", "evaluate", "benchmark-collect", "hypothesis-report",
]
_ARTIFACTS = frozenset(ArtifactKind.__args__)
_STAGES = frozenset(StageKind.__args__)


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty {name}")


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _plain(value: Any) -> Any:
    if isinstance(value, ResearchSpec):
        return value.to_dict(include_metadata=False)
    if isinstance(value, datetime):
        if value.utcoffset() is None:
            raise ValueError("Expected timezone-aware datetime")
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, timedelta):
        return {"days": value.days, "seconds": value.seconds, "microseconds": value.microseconds}
    if isinstance(value, Decimal):
        # Canonical numeric value independent of Decimal exponent spelling.
        text = format(value, "f")
        return (text.rstrip("0").rstrip(".") if "." in text else text) if value else "0"
    if isinstance(value, float) and value == 0:
        return 0.0
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _hash(value: Any) -> str:
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BacktestPolicy:
    """Explicit typed execution supplement for ResearchSpec backtest leaves.

    Quote/mark references denote separate timestamped evidence, not inferred
    open prices from future-released daily bars. No file is opened by compiling.
    """

    replay: ReplayConfig
    accounting: AccountingConfig
    annualization: Annualization
    open_quotes_ref: str
    close_marks_ref: str
    corporate_actions_ref: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.replay, ReplayConfig) or not isinstance(self.accounting, AccountingConfig):
            raise ValueError("Explicit replay and accounting configurations required")
        if not isinstance(self.annualization, Annualization):
            raise ValueError("Explicit annualization required")
        _text(self.open_quotes_ref, "open quote artifact reference")
        _text(self.close_marks_ref, "close mark artifact reference")
        if self.corporate_actions_ref is not None:
            _text(self.corporate_actions_ref, "corporate actions artifact reference")
        if (self.accounting.corporate_action_policy == "none") != (self.corporate_actions_ref is None):
            raise ValueError("Corporate actions evidence must match accounting policy")

    def fingerprint(self) -> str:
        return _hash(self)

    def check_spec(self, spec: ResearchSpec) -> None:
        plan = spec.plan
        if not isinstance(plan, BacktestPlan):
            raise ValueError("Backtest policy requires backtest spec")
        replay, account = self.replay, self.accounting
        data = plan.data
        if (replay.assets != tuple(sorted(data.assets))
                or replay.assets != (account.asset,)
                or replay.calendar != spec.calendar
                or self.annualization.calendar != spec.calendar
                or replay.warmup_start != data.interval.start
                or replay.end != data.interval.end
                or replay.as_of != spec.as_of
                or account.as_of != spec.as_of):
            raise ValueError("Backtest policy asset/calendar/date scope mismatch")
        if (account.initial_cash != Decimal(str(plan.initial_cash))
                or account.currency != plan.currency
                or account.fee_bps != Decimal(str(plan.fee_bps))
                or account.slippage_bps != Decimal(str(plan.slippage_bps))):
            raise ValueError("Backtest policy differs from declared cash/currency/costs")
        valuation_sessions(replay)  # At least one complete valuation session required.
        record = data.dataset.parameters.get("calendar")
        if isinstance(record, Mapping):
            closes = tuple(datetime.fromisoformat(value).astimezone(timezone.utc) for value in record["closes"])
            replay_closes = tuple(session.close_at for session in replay.sessions)
            expected = tuple(close for close in closes if replay.warmup_start <= close < replay.end)
            actual = tuple(close for close in replay_closes if replay.warmup_start <= close < replay.end)
            if actual != expected or not set(replay_closes) <= set(closes):
                raise ValueError("Replay schedule differs from declared data calendar")


@dataclass(frozen=True)
class ArtifactPort:
    name: str
    kind: ArtifactKind

    def __post_init__(self) -> None:
        _text(self.name, "artifact port name")
        if self.kind not in _ARTIFACTS:
            raise ValueError("Unknown artifact kind")


@dataclass(frozen=True)
class StageInput:
    port: ArtifactPort
    producer: str | None = None
    output: str | None = None
    external_ref: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.port, ArtifactPort):
            raise ValueError("Expected typed input port")
        if self.external_ref is None:
            _text(self.producer, "producer stage")
            _text(self.output, "producer port")
        else:
            _text(self.external_ref, "external artifact reference")
            if self.producer is not None or self.output is not None:
                raise ValueError("Input cannot have both producer and external artifact")

    @property
    def digest_key(self) -> str | None:
        return None if self.external_ref is None else f"external:{self.port.kind}:{self.external_ref}"


@dataclass(frozen=True)
class Stage:
    id: str
    scope: str
    kind: StageKind
    inputs: tuple[StageInput, ...]
    outputs: tuple[ArtifactPort, ...]
    plugins: tuple[ComponentRef, ...] = ()

    def __post_init__(self) -> None:
        _text(self.id, "stage ID")
        _text(self.scope, "stage scope")
        if self.kind not in _STAGES:
            raise ValueError("Unsupported stage kind")
        if self.id != f"{self.scope}.{self.kind}":
            raise ValueError("Stage ID must match stable scope/kind")
        for name, expected in (("inputs", StageInput), ("outputs", ArtifactPort), ("plugins", ComponentRef)):
            values = tuple(getattr(self, name))
            if any(not isinstance(value, expected) for value in values):
                raise ValueError(f"Invalid stage {name}")
            object.__setattr__(self, name, values)
        if not self.outputs:
            raise ValueError("Stage must declare at least one output")
        if len({value.port.name for value in self.inputs}) != len(self.inputs):
            raise ValueError("Duplicate stage input port")
        if len({value.name for value in self.outputs}) != len(self.outputs):
            raise ValueError("Duplicate stage output port")
        _check_stage_shape(self)

    @property
    def dependencies(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.producer for item in self.inputs if item.producer is not None))


def _check_stage_shape(stage: Stage) -> None:
    """Keep stage contracts concrete; runtime cannot reinterpret artifact kinds."""
    inputs = {item.port.name: item.port.kind for item in stage.inputs}
    outputs = {item.name: item.kind for item in stage.outputs}
    # Required named inputs, optional named inputs, one typed result.
    shapes = {
        "bind-data": ({}, {}, "dataset_binding"),
        "prepare-features": ({"dataset": "dataset_binding"}, {}, "feature_batch"),
        "settle-labels": ({"dataset": "dataset_binding"}, {}, "settled_labels"),
        "fit-model": ({"features": "feature_batch", "labels": "settled_labels"}, {}, "checkpoint"),
        "inference-context": ({"dataset": "dataset_binding"}, {}, "inference_context"),
        "predict": ({"context": "inference_context"}, {"checkpoint": "checkpoint"}, "predictions"),
        "replay-intents": ({"dataset": "dataset_binding"}, {}, "scheduled_intents"),
        "simulate-accounting": (
            {"intents": "scheduled_intents", "open_quotes": "open_quotes", "close_marks": "close_marks"},
            {"corporate_actions": "corporate_actions"}, "equity_ledger",
        ),
        "portfolio-metrics": ({"equity": "equity_ledger"}, {}, "metrics"),
        "hypothesis-report": ({"comparison": "comparison"}, {}, "hypothesis_report"),
    }
    if stage.kind in shapes:
        required, optional, result = shapes[stage.kind]
        if (not required.keys() <= inputs.keys()
                or any(({**required, **optional}).get(name) != kind for name, kind in inputs.items())
                or outputs != {"result": result}):
            raise ValueError(f"Invalid artifact ports for {stage.kind}")
    elif stage.kind == "evaluate":
        if (inputs not in ({"predictions": "predictions", "labels": "settled_labels"},
                           {"equity": "equity_ledger"}) or outputs != {"result": "metrics"}):
            raise ValueError("Invalid evaluation evidence ports")
    else:
        expected_names = {f"arm-{i:03d}" for i in range(len(inputs))}
        if (len(inputs) < 2 or inputs.keys() != expected_names
                or len(set(inputs.values())) != 1
                or next(iter(inputs.values())) not in ("metrics", "checkpoint", "predictions")
                or (outputs != {"result": "benchmark_collection"}
                    and not (set(inputs.values()) == {"metrics"} and outputs == {"result": "comparison"}))):
            raise ValueError("Invalid benchmark artifact ports")

    kinds = tuple(ref.kind for ref in stage.plugins)
    exact = {"bind-data": ("dataset",), "settle-labels": ("task",), "fit-model": ("model",),
             "predict": ("model",), "simulate-accounting": (), "benchmark-collect": (), "hypothesis-report": ()}
    if stage.kind in exact:
        valid = kinds == exact[stage.kind]
    elif stage.kind == "prepare-features":
        valid = all(kind == "feature" for kind in kinds)
    elif stage.kind in ("replay-intents", "inference-context"):
        required = "strategy" if stage.kind == "replay-intents" else "task"
        valid = kinds.count(required) == 1 and all(kind in ("feature", required) for kind in kinds)
    elif stage.kind == "portfolio-metrics":
        valid = bool(kinds) and all(kind == "evaluator" for kind in kinds)
    else:
        required_tasks = 1 if "predictions" in inputs else 0
        valid = (kinds.count("task") == required_tasks and "evaluator" in kinds
                 and all(kind in ("task", "evaluator") for kind in kinds))
    if not valid:
        raise ValueError(f"Invalid plugin families for {stage.kind}")


@dataclass(frozen=True)
class ResolvedPlugin:
    kind: str
    id: str
    version: str
    descriptor_sha256: str

    def __post_init__(self) -> None:
        ComponentRef(self.kind, self.id, self.version)
        if not _digest(self.descriptor_sha256):
            raise ValueError("Expected exact descriptor SHA-256")

    @property
    def key(self) -> tuple[str, str, str]:
        return self.kind, self.id, self.version


def validate_graph(stages: tuple[Stage, ...]) -> None:
    """Require topological order, unique producers and exact artifact types."""
    seen: dict[str, dict[str, ArtifactKind]] = {}
    if not stages:
        raise ValueError("Execution plan must contain stages")
    for stage in stages:
        if not isinstance(stage, Stage) or stage.id in seen:
            raise ValueError("Invalid or duplicate stage ID")
        for binding in stage.inputs:
            if binding.external_ref is not None:
                continue
            if binding.producer not in seen:
                raise ValueError("Missing or forward stage dependency (cycle or invalid ordering)")
            actual = seen[binding.producer].get(binding.output)
            if actual != binding.port.kind:
                raise ValueError("Stage input artifact type or output name mismatch")
        seen[stage.id] = {port.name: port.kind for port in stage.outputs}


def _workflow_stages(spec: ResearchSpec) -> tuple[tuple[str, str], ...]:
    def leaf(child: ResearchSpec, scope: str) -> tuple[tuple[str, str], ...]:
        by_workflow = {
            "backtest": ("bind-data", "replay-intents", "simulate-accounting", "portfolio-metrics"),
            "train": ("bind-data", "prepare-features", "settle-labels", "fit-model"),
            "infer": ("bind-data", "inference-context", "predict"),
            "evaluate": ("evaluate",),
        }
        return tuple((scope, kind) for kind in by_workflow[child.kind])

    if isinstance(spec.plan, (BenchmarkPlan, HypothesisPlan)):
        group = spec.plan.benchmark if isinstance(spec.plan, HypothesisPlan) else spec.plan
        stages = tuple(item for i, child in enumerate(group.experiments) for item in leaf(child, f"arm-{i:03d}"))
        stages += (("root", "benchmark-collect"),)
        if isinstance(spec.plan, HypothesisPlan):
            stages += (("root", "hypothesis-report"),)
        return stages
    return leaf(spec, "root")


@dataclass(frozen=True)
class ExecutionPlan:
    spec: ResearchSpec
    stages: tuple[Stage, ...]
    plugins: tuple[ResolvedPlugin, ...]
    backtest_policies: tuple[tuple[str, BacktestPolicy], ...] = ()
    schema_version: int = PLAN_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != PLAN_VERSION:
            raise ValueError("Unsupported execution plan schema version")
        if not isinstance(self.spec, ResearchSpec):
            raise ValueError("Expected validated ResearchSpec")
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "plugins", tuple(self.plugins))
        policies = tuple((scope, policy) for scope, policy in self.backtest_policies)
        object.__setattr__(self, "backtest_policies", policies)
        validate_graph(self.stages)
        expected = _workflow_stages(self.spec)
        if tuple((stage.scope, stage.kind) for stage in self.stages) != expected:
            raise ValueError("Execution stages do not match research workflow")
        expected_policies = {scope for scope, kind in expected if kind == "replay-intents"}
        if {scope for scope, _ in policies} != expected_policies:
            raise ValueError("Backtest policy scope differs from workflow")
        if any(not isinstance(plugin, ResolvedPlugin) for plugin in self.plugins):
            raise ValueError("Invalid resolved plugin identity")
        resolved = {plugin.key for plugin in self.plugins}
        if len(resolved) != len(self.plugins):
            raise ValueError("Duplicate resolved plugin identity")
        for stage in self.stages:
            for ref in stage.plugins:
                if (ref.kind, ref.id, ref.version) not in resolved:
                    raise ValueError("Stage references unresolved plugin")
        if len({scope for scope, _ in policies}) != len(policies) or any(
            not isinstance(policy, BacktestPolicy) for _, policy in policies
        ):
            raise ValueError("Duplicate or invalid backtest policy binding")
        if isinstance(self.spec.plan, (BenchmarkPlan, HypothesisPlan)):
            group = self.spec.plan.benchmark if isinstance(self.spec.plan, HypothesisPlan) else self.spec.plan
            leaves = {f"arm-{i:03d}": child for i, child in enumerate(group.experiments)}
        else:
            leaves = {"root": self.spec}
        for scope, policy in policies:
            policy.check_spec(leaves[scope])
        # Stage wiring is not caller-editable semantics. Rebuild the pure
        # template against the frozen spec/policies (no registry lookup or
        # execution), checking bindings, external refs, plugin parameters,
        # arm collectors, and the exact resolved identity set.
        expected_graph = _Compiler(None, dict(policies))
        expected_graph.build(self.spec)
        if _canonical(self.stages) != _canonical(tuple(expected_graph.stages)):
            raise ValueError("Stage bindings or component refs differ from research workflow")
        expected_refs = {(ref.kind, ref.id, ref.version) for stage in expected_graph.stages for ref in stage.plugins}
        if resolved != expected_refs:
            raise ValueError("Resolved plugin set differs from research workflow")

    def verify_registry(self, registry: Registry, *, policy: ValidationPolicy = ValidationPolicy()) -> None:
        """Revalidate exact identities and normalized semantics against trusted metadata."""
        for plugin in self.plugins:
            descriptor = registry.lookup(plugin.id, family=plugin.kind, version=plugin.version)
            if _hash(descriptor.payload()) != plugin.descriptor_sha256:
                raise ValueError(f"Resolved plugin descriptor changed: {plugin.id}")
        current = compile_plan(self.spec, registry, backtest_policies=dict(self.backtest_policies), policy=policy)
        if current.canonical_json() != self.canonical_json():
            raise ValueError("Execution plan differs from canonical validated compilation")

    def to_dict(self) -> dict[str, Any]:
        result = _plain(self)
        for stage, record in zip(self.stages, result["stages"]):
            record["dependencies"] = list(stage.dependencies)
        result["backtest_policy_sha256"] = {scope: policy.fingerprint() for scope, policy in self.backtest_policies}
        return result

    def canonical_json(self) -> str:
        return _canonical(self.to_dict())

    def fingerprint(self) -> str:
        return sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def required_input_digests(self) -> tuple[str, ...]:
        """Runtime identity requirements, not proof snapshots already exist."""
        keys = {binding.digest_key for stage in self.stages for binding in stage.inputs
                if binding.digest_key is not None}
        keys.update(f"dataset:{stage.id}" for stage in self.stages if stage.kind == "bind-data")
        return tuple(sorted(keys))

    def idempotency_key(self, input_digests: Mapping[str, str], *, code_sha256: str) -> str:
        """Bind execution reuse to exact immutable data/artifact identities.

        Dataset keys identify resolved point-in-time source/snapshot evidence,
        not a mutable filename. No reuse key is granted for missing identities.
        The caller must supply a verified digest of the executing code/runtime;
        a semantic plan is not proof that two code revisions behave identically.
        """
        if not isinstance(input_digests, Mapping) or set(input_digests) != set(self.required_input_digests()):
            raise ValueError("Expected exact runtime input digest keys")
        if any(not _digest(value) for value in input_digests.values()):
            raise ValueError("Runtime inputs require lowercase SHA-256 digests")
        if not _digest(code_sha256):
            raise ValueError("Execution requires an explicit code SHA-256 digest")
        return _hash({"plan": self.fingerprint(), "code_sha256": code_sha256, "input_digests": input_digests})


def _port(name: str, kind: ArtifactKind) -> ArtifactPort:
    return ArtifactPort(name, kind)


def _from(stage: Stage, name: str) -> StageInput:
    if len(stage.outputs) != 1:
        raise ValueError("Explicit output selection required")
    output = stage.outputs[0]
    return StageInput(_port(name, output.kind), stage.id, output.name)


def _external(name: str, kind: ArtifactKind, ref: str) -> StageInput:
    return StageInput(_port(name, kind), external_ref=ref)


def _cohort_key(spec: ResearchSpec) -> str:
    plan = spec.plan
    data, task = getattr(plan, "data", None), getattr(plan, "task", None)
    return _canonical({
        "assets": tuple(sorted(data.assets)) if data else None,
        "interval": data.interval if data else None,
        "task": task,
        "evidence_kind": getattr(plan, "evidence_kind", None),
        "calendar": spec.calendar,
    })


class _Compiler:
    def __init__(self, registry: Registry | None, policies: Mapping[str, BacktestPolicy]) -> None:
        self.registry, self.policies = registry, policies
        self.used_policies: dict[str, BacktestPolicy] = {}
        self.stages: list[Stage] = []
        self.plugins: dict[tuple[str, str, str], ResolvedPlugin] = {}

    def add(self, scope: str, kind: StageKind, output: ArtifactKind,
            inputs: tuple[StageInput, ...] = (), plugins: tuple[ComponentRef, ...] = ()) -> Stage:
        stage = Stage(f"{scope}.{kind}", scope, kind, inputs, (_port("result", output),), plugins)
        for ref in plugins:
            key = ref.kind, ref.id, ref.version
            if self.registry is not None and key not in self.plugins:
                descriptor = self.registry.lookup(ref.id, family=ref.kind, version=ref.version)
                self.plugins[key] = ResolvedPlugin(*key, _hash(descriptor.payload()))
        self.stages.append(stage)
        return stage

    def leaf(self, spec: ResearchSpec, scope: str) -> Stage:
        plan = spec.plan
        if isinstance(plan, EvaluatePlan):
            inputs = (
                (_external("predictions", "predictions", plan.predictions),
                 _external("labels", "settled_labels", plan.labels))
                if plan.evidence_kind == "forecast" else
                (_external("equity", "equity_ledger", plan.equity),)
            )
            plugins = ((plan.task.component,) if plan.task else ()) + plan.evaluators
            return self.add(scope, "evaluate", "metrics", inputs, plugins)

        if not isinstance(plan, (BacktestPlan, TrainPlan, InferPlan)):
            raise ValueError("Expected leaf research workflow")
        data = self.add(scope, "bind-data", "dataset_binding", plugins=(plan.data.dataset,))
        data_input = (_from(data, "dataset"),)
        if isinstance(plan, BacktestPlan):
            policy = self.policies.get(scope)
            if not isinstance(policy, BacktestPolicy):
                raise ValueError(f"Explicit BacktestPolicy required for {scope}")
            policy.check_spec(spec)
            self.used_policies[scope] = policy
            replay = self.add(scope, "replay-intents", "scheduled_intents", data_input,
                              plan.data.features + (plan.strategy,))
            inputs = (_from(replay, "intents"),
                      _external("open_quotes", "open_quotes", policy.open_quotes_ref),
                      _external("close_marks", "close_marks", policy.close_marks_ref))
            if policy.corporate_actions_ref:
                inputs += (_external("corporate_actions", "corporate_actions", policy.corporate_actions_ref),)
            ledger = self.add(scope, "simulate-accounting", "equity_ledger", inputs)
            return self.add(scope, "portfolio-metrics", "metrics", (_from(ledger, "equity"),), plan.evaluators)

        if isinstance(plan, TrainPlan):
            features = self.add(scope, "prepare-features", "feature_batch", data_input, plan.data.features)
            labels = self.add(scope, "settle-labels", "settled_labels", data_input, (plan.task.component,))
            return self.add(scope, "fit-model", "checkpoint",
                            (_from(features, "features"), _from(labels, "labels")), (plan.model,))

        context = self.add(scope, "inference-context", "inference_context", data_input,
                           plan.data.features + (plan.task.component,))
        inputs = (_from(context, "context"),)
        if plan.checkpoint:
            inputs += (_external("checkpoint", "checkpoint", plan.checkpoint),)
        return self.add(scope, "predict", "predictions", inputs, (plan.model,))

    def build(self, spec: ResearchSpec) -> None:
        plan = spec.plan
        if isinstance(plan, (BenchmarkPlan, HypothesisPlan)):
            group = plan.benchmark if isinstance(plan, HypothesisPlan) else plan
            terminals = tuple(self.leaf(child, f"arm-{i:03d}") for i, child in enumerate(group.experiments))
            metric_bearing = all(stage.outputs[0].kind == "metrics" for stage in terminals)
            # A collection may hold unmatched experiments for inspection; it
            # must not silently represent comparative evidence.
            policies_match = len({policy.fingerprint() for policy in self.used_policies.values()}) <= 1
            cohorts_match = len({_cohort_key(child) for child in group.experiments}) == 1
            comparable = metric_bearing and policies_match and cohorts_match
            if isinstance(plan, HypothesisPlan):
                if not metric_bearing:
                    raise ValueError("Hypothesis requires metric-bearing backtest or evaluation arms")
                if not policies_match:
                    raise ValueError("Hypothesis backtest policies must match roster, evidence, costs and annualization")
                if not cohorts_match:
                    raise ValueError("Hypothesis requires matching static research cohorts")
                if self.registry is not None:
                    for child in group.experiments:
                        declared = {}
                        for ref in child.plan.evaluators:
                            declared.update(self.registry.lookup(ref.id, family="evaluator", version=ref.version)
                                            .compatibility.metrics)
                        if declared.get(plan.metric) != plan.direction:
                            raise ValueError("Hypothesis metric and direction must be declared in each arm")
            collected = self.add("root", "benchmark-collect",
                                 "comparison" if comparable else "benchmark_collection",
                                 tuple(_from(terminal, f"arm-{i:03d}") for i, terminal in enumerate(terminals)))
            if isinstance(plan, HypothesisPlan):
                self.add("root", "hypothesis-report", "hypothesis_report", (_from(collected, "comparison"),))
        else:
            self.leaf(spec, "root")
        if self.policies.keys() != self.used_policies.keys():
            raise ValueError("Unused or missing backtest policy bindings")
    def compile(self, spec: ResearchSpec) -> ExecutionPlan:
        self.build(spec)
        return ExecutionPlan(spec, tuple(self.stages), tuple(self.plugins[key] for key in sorted(self.plugins)),
                             tuple(sorted(self.used_policies.items())))


def compile_plan(spec: ResearchSpec | Mapping[str, object], registry: Registry, *,
                 backtest_policies: Mapping[str, BacktestPolicy] | None = None,
                 policy: ValidationPolicy = ValidationPolicy()) -> ExecutionPlan:
    """Validate and compile only; never execute or resolve mutable input data.

    Policy scope is "root" for a single backtest; "arm-000", "arm-001", etc.
    for ordered benchmark/hypothesis arms. Non-backtest leaves need no policy.
    """
    validated = validate(spec, registry, policy=policy)
    if not validated.valid:
        summary = "; ".join(f"{issue.path}: {issue.message}" for issue in validated.issues if issue.severity == "error")
        raise ValueError(f"Research plan failed validation: {summary}")
    if backtest_policies is not None and not isinstance(backtest_policies, Mapping):
        raise ValueError("Backtest policies must be mapped by scope")
    policies = {} if backtest_policies is None else dict(backtest_policies)
    # Copy only the canonical semantic specification, dropping volatile metadata.
    normalized = ResearchSpec.from_json(validated.spec.canonical_json(include_metadata=False))
    return _Compiler(registry, policies).compile(normalized)
