"""Versioned, immutable research plans shared by every Finthesis experience.

A spec describes intent, not an executed run or permission to spend/access
resources. Registry resolution, data rights, engine execution, and artifact
provenance are deliberately outside this module.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import re
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .contracts import ComponentFamily, HorizonUnit

SCHEMA_VERSION = 1
_ID = re.compile(r"[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)+")
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?")
_FAMILIES = ("dataset", "feature", "task", "model", "strategy", "evaluator")


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _int(value: object, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value: object, name: str, minimum: float | None = None) -> None:
    if type(value) not in (float, int):
        raise ValueError(f"{name} must be a finite number")
    try:
        valid = isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (minimum is not None and value < minimum):
        raise ValueError(f"{name} must be finite and within its bounds")


def _float(value: object, name: str, minimum: float | None = None) -> float:
    _number(value, name, minimum)
    # A typed number carries one semantic representation irrespective of JSON
    # integer/float spelling or the sign bit of zero.
    return float(value) if value != 0 else 0.0


def _exact_version(value: object) -> bool:
    match = _VERSION.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return False
    prerelease = (match.group("pre") or "").split(".")
    return not any(part.isdigit() and len(part) > 1 and part.startswith("0") for part in prerelease)


def _instant(value: datetime | str, name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"Invalid {name} timestamp") from error
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware timestamp")
    return value.astimezone(timezone.utc)


def _freeze_json(value: Any) -> Any:
    """Validate plain JSON values and copy nested mutable inputs."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        _number(value, "JSON number")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_json(item) for item in value)
    raise ValueError("Expected JSON-serializable value")


def _object(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return value


@dataclass(frozen=True)
class ComponentRef:
    kind: ComponentFamily
    id: str
    version: str
    # Arbitrary parameter JSON retains scalar types; descriptor-aware
    # normalization belongs to composition validation.
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in _FAMILIES:
            raise ValueError("Unknown component kind")
        if not isinstance(self.id, str) or not _ID.fullmatch(self.id):
            raise ValueError("Expected namespaced component ID")
        if not _exact_version(self.version):
            raise ValueError("Expected exact semantic component version")
        object.__setattr__(self, "parameters", _freeze_json(_object(self.parameters, "parameters")))


@dataclass(frozen=True)
class Budget:
    """Explicit run ceilings; declarations do not grant network/spend access."""

    max_seconds: int
    max_workers: int
    max_cost_cents: int
    allow_network: bool

    def __post_init__(self) -> None:
        _int(self.max_seconds, "max_seconds", 1)
        _int(self.max_workers, "max_workers", 1)
        _int(self.max_cost_cents, "max_cost_cents")
        if type(self.allow_network) is not bool:
            raise ValueError("allow_network must be boolean")


@dataclass(frozen=True)
class TimeRange:
    """Observation window [start, end), in UTC instants."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _instant(self.start, "start"))
        object.__setattr__(self, "end", _instant(self.end, "end"))
        if self.start >= self.end:
            raise ValueError("Expected time range start < end")


def _ref(value: Any, kind: str) -> None:
    if not isinstance(value, ComponentRef) or value.kind != kind:
        raise ValueError(f"Expected {kind} component reference")


def _refs(value: Any, kind: str, *, required: bool = False) -> tuple[ComponentRef, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Expected sequence of {kind} references")
    refs = tuple(value)
    for ref in refs:
        _ref(ref, kind)
    if required and not refs:
        raise ValueError(f"At least one {kind} reference required")
    if len({_canonical(_plain(ref)) for ref in refs}) != len(refs):
        raise ValueError(f"Duplicate {kind} reference")
    return refs


@dataclass(frozen=True)
class DataPlan:
    """Shared bounded market-data selection; the provider resolves the assets."""

    dataset: ComponentRef
    interval: TimeRange
    assets: tuple[str, ...]
    features: tuple[ComponentRef, ...]

    def __post_init__(self) -> None:
        _ref(self.dataset, "dataset")
        if not isinstance(self.interval, TimeRange):
            raise ValueError("Expected TimeRange")
        if not isinstance(self.assets, (tuple, list)) or not self.assets:
            raise ValueError("At least one asset required")
        for asset in self.assets:
            _text(asset, "asset")
        if len(set(self.assets)) != len(self.assets):
            raise ValueError("Duplicate assets")
        object.__setattr__(self, "assets", tuple(self.assets))
        object.__setattr__(self, "features", _refs(self.features, "feature"))


@dataclass(frozen=True)
class TaskPlan:
    """Execution-time target configuration, distinct from constructor params."""

    component: ComponentRef
    horizon: int
    horizon_unit: HorizonUnit
    price_field: str

    def __post_init__(self) -> None:
        _ref(self.component, "task")
        _int(self.horizon, "horizon", 1)
        if self.horizon_unit not in ("utc_day", "session"):
            raise ValueError("Unknown horizon unit")
        _text(self.price_field, "price_field")


@dataclass(frozen=True)
class BacktestPlan:
    kind: ClassVar[str] = "backtest"
    data: DataPlan
    strategy: ComponentRef
    evaluators: tuple[ComponentRef, ...]
    initial_cash: float
    currency: str
    fee_bps: float
    slippage_bps: float

    def __post_init__(self) -> None:
        if not isinstance(self.data, DataPlan):
            raise ValueError("Expected data plan")
        _ref(self.strategy, "strategy")
        object.__setattr__(self, "evaluators", _refs(self.evaluators, "evaluator", required=True))
        object.__setattr__(self, "initial_cash", _float(self.initial_cash, "initial_cash", 0))
        if self.initial_cash == 0:
            raise ValueError("initial_cash must be positive")
        _text(self.currency, "currency")
        object.__setattr__(self, "fee_bps", _float(self.fee_bps, "fee_bps", 0))
        object.__setattr__(self, "slippage_bps", _float(self.slippage_bps, "slippage_bps", 0))


@dataclass(frozen=True)
class TrainPlan:
    kind: ClassVar[str] = "train"
    data: DataPlan
    task: TaskPlan
    model: ComponentRef

    def __post_init__(self) -> None:
        if not isinstance(self.data, DataPlan):
            raise ValueError("Expected data plan")
        if not isinstance(self.task, TaskPlan):
            raise ValueError("Expected explicit task plan")
        _ref(self.model, "model")


@dataclass(frozen=True)
class InferPlan:
    kind: ClassVar[str] = "infer"
    data: DataPlan
    task: TaskPlan
    model: ComponentRef
    mode: Literal["offline", "live"]
    checkpoint: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data, DataPlan):
            raise ValueError("Expected data plan")
        if not isinstance(self.task, TaskPlan):
            raise ValueError("Expected explicit task plan")
        _ref(self.model, "model")
        if self.mode not in ("offline", "live"):
            raise ValueError("Inference mode must be offline or live")
        if self.checkpoint is not None:
            _text(self.checkpoint, "checkpoint")


@dataclass(frozen=True)
class EvaluatePlan:
    kind: ClassVar[str] = "evaluate"
    evaluators: tuple[ComponentRef, ...]
    evidence_kind: Literal["forecast", "portfolio"]
    predictions: str | None = None
    labels: str | None = None
    task: TaskPlan | None = None
    equity: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "evaluators", _refs(self.evaluators, "evaluator", required=True))
        if self.evidence_kind == "forecast":
            _text(self.predictions, "predictions artifact")
            _text(self.labels, "labels artifact")
            if not isinstance(self.task, TaskPlan):
                raise ValueError("Expected explicit task plan")
            if self.equity is not None:
                raise ValueError("Forecast evaluation cannot include equity")
        elif self.evidence_kind == "portfolio":
            _text(self.equity, "equity artifact")
            if any(item is not None for item in (self.predictions, self.labels, self.task)):
                raise ValueError("Portfolio evaluation cannot include forecast evidence")
        else:
            raise ValueError("Unknown evaluation evidence kind")


@dataclass(frozen=True)
class BenchmarkPlan:
    kind: ClassVar[str] = "benchmark"
    experiments: tuple["ResearchSpec", ...]
    baseline: str

    def __post_init__(self) -> None:
        if not isinstance(self.experiments, (tuple, list)) or len(self.experiments) < 2:
            raise ValueError("Benchmark requires at least two experiments")
        if any(not isinstance(spec, ResearchSpec) or spec.kind in ("benchmark", "hypothesis")
               for spec in self.experiments):
            raise ValueError("Benchmark experiments must be leaf specs")
        specs = tuple(self.experiments)
        ids = tuple(spec.fingerprint() for spec in specs)
        if len(set(ids)) != len(ids) or self.baseline not in ids:
            raise ValueError("Expected distinct experiments and baseline fingerprint")
        if len({spec.kind for spec in specs}) != 1:
            raise ValueError("Benchmark experiments must share workflow kind")
        object.__setattr__(self, "experiments", specs)


@dataclass(frozen=True)
class HypothesisPlan:
    kind: ClassVar[str] = "hypothesis"
    statement: str
    benchmark: BenchmarkPlan
    candidate: str  # Predeclared experiment fingerprint, not chosen after evaluation.
    metric: str
    direction: Literal["higher", "lower"]
    minimum_improvement: float

    def __post_init__(self) -> None:
        _text(self.statement, "hypothesis statement")
        _text(self.metric, "decision metric")
        if not isinstance(self.benchmark, BenchmarkPlan):
            raise ValueError("Expected benchmark plan")
        if (self.candidate == self.benchmark.baseline
                or self.candidate not in {spec.fingerprint() for spec in self.benchmark.experiments}):
            raise ValueError("Hypothesis candidate must identify a nonbaseline experiment")
        if self.direction not in ("higher", "lower"):
            raise ValueError("Expected metric direction higher or lower")
        object.__setattr__(self, "minimum_improvement",
                           _float(self.minimum_improvement, "minimum absolute improvement", 0))


Plan = BacktestPlan | TrainPlan | InferPlan | EvaluatePlan | BenchmarkPlan | HypothesisPlan
_PLANS = {plan.kind: plan for plan in (
    BacktestPlan, TrainPlan, InferPlan, EvaluatePlan, BenchmarkPlan, HypothesisPlan,
)}


@dataclass(frozen=True)
class ResearchSpec:
    as_of: datetime
    timezone: str
    calendar: str
    seed: int
    budget: Budget
    plan: Plan
    schema_version: int = SCHEMA_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported ResearchSpec schema_version")
        if type(self.plan) not in _PLANS.values():
            raise ValueError("Unsupported research plan type")
        object.__setattr__(self, "as_of", _instant(self.as_of, "as_of"))
        _text(self.timezone, "timezone")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError("Expected IANA timezone") from error
        _text(self.calendar, "calendar")
        _int(self.seed, "seed")
        if self.seed >= 2**32:
            raise ValueError("seed must fit uint32")
        if not isinstance(self.budget, Budget):
            raise ValueError("Expected explicit budget")
        object.__setattr__(self, "metadata", _freeze_json(_object(self.metadata, "metadata")))
        if isinstance(self.plan, (BacktestPlan, TrainPlan, InferPlan)):
            if self.plan.data.interval.end > self.as_of:
                raise ValueError("Data interval cannot extend beyond as_of")
        task = getattr(self.plan, "task", None)
        if task is not None and (task.horizon_unit == "utc_day") != (self.calendar == "utc_daily"):
            raise ValueError("Task horizon unit does not match calendar")
        benchmark = (self.plan.benchmark if isinstance(self.plan, HypothesisPlan) else self.plan)
        if isinstance(benchmark, BenchmarkPlan):
            for spec in benchmark.experiments:
                if (spec.as_of, spec.timezone, spec.calendar) != (self.as_of, self.timezone, self.calendar):
                    raise ValueError("Benchmark children must share as_of, timezone, calendar")
                if spec.budget.max_workers > self.budget.max_workers:
                    raise ValueError("Child worker budget exceeds parent budget")
                if spec.budget.allow_network and not self.budget.allow_network:
                    raise ValueError("Child network budget exceeds parent budget")
            if sum(spec.budget.max_seconds for spec in benchmark.experiments) > self.budget.max_seconds:
                raise ValueError("Total child time budget exceeds parent budget")
            if sum(spec.budget.max_cost_cents for spec in benchmark.experiments) > self.budget.max_cost_cents:
                raise ValueError("Total child cost budget exceeds parent budget")

    @property
    def kind(self) -> str:
        return self.plan.kind

    def to_dict(self, *, include_metadata: bool = True) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "as_of": _plain(self.as_of),
            "timezone": self.timezone,
            "calendar": self.calendar,
            "seed": self.seed,
            "budget": _plain(self.budget, include_metadata),
            "plan": _plain(self.plan, include_metadata),
            **({"metadata": _plain(self.metadata)} if include_metadata else {}),
        }

    def canonical_json(self, *, include_metadata: bool = True) -> str:
        return _canonical(self.to_dict(include_metadata=include_metadata))

    def fingerprint(self) -> str:
        """SHA-256 of canonical semantic plan; metadata excluded recursively."""
        return sha256(self.canonical_json(include_metadata=False).encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ResearchSpec":
        raw = dict(_object(value, "ResearchSpec"))
        kind = raw.pop("kind", None)
        if not isinstance(kind, str) or kind not in _PLANS:
            raise ValueError("Unknown workflow kind")
        if "schema_version" not in raw:
            raise ValueError("schema_version is required")
        if "budget" in raw:
            raw["budget"] = _construct(Budget, raw["budget"])
        if "plan" in raw:
            raw["plan"] = _parse_plan(kind, raw["plan"])
        return _construct(cls, raw)

    @classmethod
    def from_json(cls, serialized: str) -> "ResearchSpec":
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate JSON key {key!r}")
                result[key] = value
            return result

        def invalid(token: str) -> None:
            raise ValueError(f"Nonfinite JSON constant {token}")

        return cls.from_dict(json.loads(serialized, object_pairs_hook=unique, parse_constant=invalid))


def _plain(value: Any, include_metadata: bool = True) -> Any:
    if isinstance(value, ResearchSpec):
        return value.to_dict(include_metadata=include_metadata)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name), include_metadata) for item in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item, include_metadata) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item, include_metadata) for item in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _construct(cls: type, value: Any) -> Any:
    raw = dict(_object(value, cls.__name__))
    try:
        return cls(**raw)
    except TypeError as error:
        raise ValueError(f"Invalid fields for {cls.__name__}: {error}") from error


def _parse_array(value: Any, parse: Any) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("Expected JSON array")
    return tuple(parse(item) for item in value)


def _parse_ref(value: Any) -> ComponentRef:
    return _construct(ComponentRef, value)


def _parse_data(value: Any) -> DataPlan:
    raw = dict(_object(value, "data"))
    if "dataset" in raw:
        raw["dataset"] = _parse_ref(raw["dataset"])
    if "interval" in raw:
        raw["interval"] = _construct(TimeRange, raw["interval"])
    if "features" in raw:
        raw["features"] = _parse_array(raw["features"], _parse_ref)
    return _construct(DataPlan, raw)


def _parse_leaf(value: Any) -> ResearchSpec:
    raw = _object(value, "benchmark child")
    if raw.get("kind") in ("benchmark", "hypothesis"):
        raise ValueError("Benchmark experiments must be leaf specs")
    return ResearchSpec.from_dict(raw)


def _parse_plan(kind: str, value: Any) -> Plan:
    raw = dict(_object(value, "plan"))
    if kind in ("backtest", "train", "infer") and "data" in raw:
        raw["data"] = _parse_data(raw["data"])
    for key in ("strategy", "model"):
        if key in raw and raw[key] is not None:
            raw[key] = _parse_ref(raw[key])
    if "task" in raw and raw["task"] is not None:
        task = dict(_object(raw["task"], "task"))
        if "component" in task:
            task["component"] = _parse_ref(task["component"])
        raw["task"] = _construct(TaskPlan, task)
    if "evaluators" in raw:
        raw["evaluators"] = _parse_array(raw["evaluators"], _parse_ref)
    if kind == "benchmark" and "experiments" in raw:
        raw["experiments"] = _parse_array(raw["experiments"], _parse_leaf)
    if kind == "hypothesis" and "benchmark" in raw:
        raw["benchmark"] = _parse_plan("benchmark", raw["benchmark"])
    return _construct(_PLANS[kind], raw)
