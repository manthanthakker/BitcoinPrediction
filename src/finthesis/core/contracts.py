"""Minimal typed contracts for Finthesis components.

Timestamp fields are timezone-aware instants, normalized to UTC on construction. A provider supplies observations
available at its requested as-of instant; forecast and strategy contexts never
carry future observations. Training and evaluation receive settled labels only.
These small local guards are not a sandbox: the future engine owns snapshot
provenance, split policies, artifact validation, and plugin execution isolation.

The contract uses standard-library values so a plugin need not import a data
vendor, ML framework, agent, or UI simply to declare its interface.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Literal, Mapping, Protocol, TypeVar, runtime_checkable


ComponentFamily = Literal["dataset", "feature", "task", "model", "strategy", "evaluator"]
HorizonUnit = Literal["utc_day", "session"]
OutputKind = Literal["point", "probability", "quantile"]


def _utc(timestamp: datetime, name: str) -> datetime:
    if timestamp.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    # Datetimes sharing a ZoneInfo instance compare wall-clock fields rather
    # than instants across the repeated DST hour. Canonical UTC eliminates
    # that ambiguity in every availability, ordering and settlement check.
    return timestamp.astimezone(timezone.utc)


def _normalize_times(record: object, *names: str) -> None:
    for name in names:
        object.__setattr__(record, name, _utc(getattr(record, name), name))


def _require_available(observations: tuple["Observation", ...], cutoff: datetime) -> None:
    cutoff = _utc(cutoff, "cutoff")
    if any(row.available_at > cutoff for row in observations):
        raise ValueError("Observation is not available at cutoff")


def _require_settled(labels: tuple["SettledLabel", ...], cutoff: datetime) -> None:
    cutoff = _utc(cutoff, "cutoff")
    if any(label.settled_at > cutoff for label in labels):
        raise ValueError("Label has not settled at cutoff")


@dataclass(frozen=True)
class ComponentManifest:
    """Declarative scaffold; the registry will own version/ID resolution.

    IDs are namespaced by convention (for example, "example/feature"). Example
    stubs are not automatically registered. Dependency and network fields
    describe requirements, not permissions.
    """

    id: str
    family: ComponentFamily
    version: str
    description: str
    license: str
    capabilities: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    network_required: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "capabilities", tuple(self.capabilities))
        object.__setattr__(self, "dependencies", tuple(self.dependencies))


@dataclass(frozen=True)
class Observation:
    """One asset/time observation; values may contain raw or derived features."""

    asset: str
    observed_at: datetime
    available_at: datetime
    values: Mapping[str, float]

    def __post_init__(self) -> None:
        _normalize_times(self, "observed_at", "available_at")
        if self.available_at < self.observed_at:
            raise ValueError("available_at cannot precede observed_at")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


@dataclass(frozen=True)
class DataRequest:
    """Select observations in [start, end), as known at as_of.

    Calendar is an explicit identifier, not an assumed universal daily clock.
    """

    assets: tuple[str, ...]
    start: datetime
    end: datetime
    as_of: datetime
    calendar: str

    def __post_init__(self) -> None:
        _normalize_times(self, "start", "end", "as_of")
        if self.start >= self.end:
            raise ValueError("Expected start < end")
        object.__setattr__(self, "assets", tuple(self.assets))


@dataclass(frozen=True)
class SnapshotMetadata:
    """Provenance for selected observations; source and content hashes differ.

    Source hashes identify the complete input revision, not a historical
    availability guarantee. Content hashes identify the selected request and
    eligible observations independently of unavailable future rows.
    """

    provider_id: str
    source_revision: str
    source_sha256: str
    snapshot_sha256: str
    license: str
    calendar: str
    units: Mapping[str, str]
    adjustment_policy: str
    missing_policy: str
    availability_policy: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))


@dataclass(frozen=True)
class DatasetSnapshot:
    """A point-in-time batch from a provider; no vendor-specific frame type."""

    request: DataRequest
    observations: tuple[Observation, ...]
    metadata: SnapshotMetadata | None = None

    def __post_init__(self) -> None:
        rows = tuple(self.observations)
        _require_available(rows, self.request.as_of)
        for row in rows:
            if row.asset not in self.request.assets:
                raise ValueError("Observation asset was not requested")
            if not self.request.start <= row.observed_at < self.request.end:
                raise ValueError("Observation lies outside [start, end)")
        object.__setattr__(self, "observations", rows)


@dataclass(frozen=True)
class ObservationContext:
    """Feature computation inputs, bounded to an availability cutoff."""

    as_of: datetime
    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        _normalize_times(self, "as_of")
        rows = tuple(self.observations)
        _require_available(rows, self.as_of)
        object.__setattr__(self, "observations", rows)


@dataclass(frozen=True)
class FeatureBatch:
    """Indexed, timestamped derived values (same time semantics as observations)."""

    rows: tuple[Observation, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(self.rows))


@dataclass(frozen=True)
class TaskRequest:
    """Horizon semantics are explicit rather than inferred from the dataset."""

    target: str
    horizon: int
    horizon_unit: HorizonUnit
    calendar: str

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")


@dataclass(frozen=True)
class TaskDefinition:
    """Minimal target/output description; labels are produced separately."""

    request: TaskRequest
    output_kind: OutputKind


@dataclass(frozen=True)
class SettledLabel:
    """One target at a forecast origin, with independent settlement timing."""

    asset: str
    origin_at: datetime
    target_end: datetime
    settled_at: datetime
    value: float

    def __post_init__(self) -> None:
        _normalize_times(self, "origin_at", "target_end", "settled_at")
        if not self.origin_at < self.target_end <= self.settled_at:
            raise ValueError("Expected origin_at < target_end <= settled_at")


@dataclass(frozen=True)
class TrainingContext:
    """The fit cutoff and eligible labels; not a holdout or split policy."""

    cutoff: datetime
    task: TaskDefinition
    features: FeatureBatch
    labels: tuple[SettledLabel, ...]

    def __post_init__(self) -> None:
        _normalize_times(self, "cutoff")
        _require_available(self.features.rows, self.cutoff)
        labels = tuple(self.labels)
        _require_settled(labels, self.cutoff)
        object.__setattr__(self, "labels", labels)


@dataclass(frozen=True)
class InferenceContext:
    """The forecast origin with available inputs only; no target labels."""

    origin_at: datetime
    task: TaskDefinition
    features: FeatureBatch
    # Resolved by the caller using the task's calendar, never guessed by a model.
    target_ends: Mapping[str, datetime] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _normalize_times(self, "origin_at")
        _require_available(self.features.rows, self.origin_at)
        ends = {asset: _utc(end, "target_end") for asset, end in self.target_ends.items()}
        if any(not asset or end <= self.origin_at for asset, end in ends.items()):
            raise ValueError("Expected nonempty asset and target_end after origin")
        object.__setattr__(self, "target_ends", MappingProxyType(ends))


@dataclass(frozen=True)
class Prediction:
    """Forecast value(s) at a declared origin and future target end.

    A point or probability prediction uses value; a quantile prediction uses
    quantiles. Task-compatible output validation belongs to later features.
    """

    asset: str
    origin_at: datetime
    target_end: datetime
    value: float | None = None
    quantiles: Mapping[float, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _normalize_times(self, "origin_at", "target_end")
        if self.target_end <= self.origin_at:
            raise ValueError("target_end must follow origin_at")
        object.__setattr__(self, "quantiles", MappingProxyType(dict(self.quantiles)))


@dataclass(frozen=True)
class PredictionBatch:
    """Forecast records; neither filled orders nor realized outcomes."""

    rows: tuple[Prediction, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(self.rows))


@dataclass(frozen=True)
class DecisionContext:
    """A strategy decision uses only features available at decision_at."""

    decision_at: datetime
    features: FeatureBatch

    def __post_init__(self) -> None:
        _normalize_times(self, "decision_at")
        _require_available(self.features.rows, self.decision_at)


@dataclass(frozen=True)
class Signal:
    """Target position weight (an intent, not a live order)."""

    asset: str
    decision_at: datetime
    target_weight: float

    def __post_init__(self) -> None:
        _normalize_times(self, "decision_at")


@dataclass(frozen=True)
class EquityPoint:
    """Minimal simulated portfolio evidence; no broker connection."""

    at: datetime
    equity: float
    turnover: float
    costs: float

    def __post_init__(self) -> None:
        _normalize_times(self, "at")


@dataclass(frozen=True)
class EvaluationContext:
    """Settled evaluation evidence, with either forecasts or simulated equity.

    Metric-specific required evidence and matched-cohort validation are owned
    by evaluator implementations, not assumed by this initially shared shape.
    """

    as_of: datetime
    predictions: PredictionBatch = field(default_factory=lambda: PredictionBatch(()))
    labels: tuple[SettledLabel, ...] = ()
    equity: tuple[EquityPoint, ...] = ()

    def __post_init__(self) -> None:
        _normalize_times(self, "as_of")
        labels = tuple(self.labels)
        equity = tuple(self.equity)
        _require_settled(labels, self.as_of)
        if any(row.target_end > self.as_of for row in self.predictions.rows):
            raise ValueError("Prediction target has not matured at evaluation cutoff")
        if any(point.at > self.as_of for point in equity):
            raise ValueError("Equity evidence follows evaluation cutoff")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "equity", equity)


@dataclass(frozen=True)
class MetricResult:
    """Named metric values; later evidence schema adds cohort and provenance."""

    values: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


StateT = TypeVar("StateT")
StateContraT = TypeVar("StateContraT", contravariant=True)


@runtime_checkable
class DatasetProvider(Protocol):
    def snapshot(self, request: DataRequest) -> DatasetSnapshot: ...


@runtime_checkable
class Feature(Protocol):
    def transform(self, context: ObservationContext) -> FeatureBatch: ...


@runtime_checkable
class Task(Protocol):
    def define(self, request: TaskRequest) -> TaskDefinition: ...


@runtime_checkable
class Model(Protocol[StateContraT]):
    """Inference-only models may use a preloaded state or None."""

    def predict(self, state: StateContraT, context: InferenceContext) -> PredictionBatch: ...


@runtime_checkable
class TrainableModel(Model[StateT], Protocol[StateT]):
    """Fit is optional; its state stays opaque to other components."""

    def fit(self, context: TrainingContext) -> StateT: ...


@runtime_checkable
class Strategy(Protocol):
    def signal(self, context: DecisionContext) -> tuple[Signal, ...]: ...


@runtime_checkable
class Evaluator(Protocol):
    def evaluate(self, context: EvaluationContext) -> MetricResult: ...
