"""Resolve and freeze point-in-time forecast inputs before execution reuse.

A bound dataset contains the actual immutable snapshots used for the requested
origins, not a mutable provider or path. Feature construction and label
construction consume separate evidence. No model is involved in resolution.
"""

from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from typing import Any, Iterable, Mapping

from ...components.tasks.targets import SessionCalendar, target_end
from ...core.contracts import (
    DataRequest, DatasetProvider, DatasetSnapshot, Feature, InferenceContext, Observation,
    SettledLabel, SnapshotMetadata, Task, TaskDefinition, TaskRequest,
)
from ...core.label_contracts import LabelTask
from ...core.research_spec import ComponentRef, DataPlan, TaskPlan, TimeRange
from ..pit import compose_features, fetch_snapshot, snapshot_rows
from .splits import FoldWindow, SplitSchedule, origin_context

DAY = timedelta(days=1)
EPSILON = timedelta(microseconds=1)


def utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Expected timezone-aware timestamp")
    return value.astimezone(timezone.utc)


def plain(value: Any) -> Any:
    """Canonical JSON values for immutable forecast evidence and codecs."""
    if isinstance(value, float) and value == 0:
        return 0.0
    if isinstance(value, datetime):
        return utc(value).isoformat().replace("+00:00", "Z")
    if is_dataclass(value):
        return {item.name: plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class ForecastOrigin:
    """Scheduled current close and actual authorized decision instant."""

    close_at: datetime
    decision_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "close_at", utc(self.close_at))
        object.__setattr__(self, "decision_at", utc(self.decision_at))
        if self.decision_at < self.close_at:
            raise ValueError("Decision cannot precede observed close")


@dataclass(frozen=True)
class ForecastPolicy:
    """Explicit ordered origins, exact session calendar, optional training split.

    The policy is included in the resolved dataset digest that is required
    for execution idempotency. For inference, splits and label snapshots are
    absent. Existing F01.4 target labels use earliest availability as origin.
    """

    origins: tuple[ForecastOrigin, ...]
    calendar: str
    session_closes: tuple[datetime, ...] = ()
    split: SplitSchedule | None = None
    standardize_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        origins = tuple(self.origins)
        if not origins or any(not isinstance(origin, ForecastOrigin) for origin in origins):
            raise ValueError("Explicit forecast origins required")
        if any(a.close_at >= b.close_at or a.decision_at >= b.decision_at for a, b in zip(origins, origins[1:])):
            raise ValueError("Forecast origins must be unique and chronological")
        if not isinstance(self.calendar, str) or not self.calendar.strip():
            raise ValueError("Explicit forecast calendar required")
        closes = tuple(utc(close) for close in self.session_closes)
        if self.calendar == "utc_daily":
            if closes or any(origin.close_at != origin.close_at.replace(hour=0, minute=0, second=0, microsecond=0)
                             for origin in origins):
                raise ValueError("UTC daily policy requires midnight closes, not an exchange schedule")
        else:
            SessionCalendar(self.calendar, closes)
            if not {origin.close_at for origin in origins} <= set(closes):
                raise ValueError("Forecast origin lies outside explicit session schedule")
        if self.split is not None and not isinstance(self.split, SplitSchedule):
            raise ValueError("Expected SplitSchedule")
        names = tuple(self.standardize_fields)
        if (isinstance(self.standardize_fields, str) or len(names) != len(set(names))
                or any(not isinstance(name, str) or not name.strip() for name in names)):
            raise ValueError("Invalid standardization fields")
        if names and self.split is None:
            raise ValueError("Inference must restore the checkpoint transform, not fit a new one")
        object.__setattr__(self, "origins", origins)
        object.__setattr__(self, "session_closes", closes)
        object.__setattr__(self, "standardize_fields", names)

    def fingerprint(self) -> str:
        return fingerprint(self)

    def schedule(self) -> SessionCalendar | None:
        return None if self.calendar == "utc_daily" else SessionCalendar(self.calendar, self.session_closes)

    def closes(self, start: datetime, end: datetime) -> tuple[datetime, ...]:
        """Expected close instants in [start, end), independent of prices."""
        if self.calendar != "utc_daily":
            return tuple(close for close in self.session_closes if start <= close < end)
        current = start.replace(hour=0, minute=0, second=0, microsecond=0)
        if current < start:
            current += DAY
        closes = []
        while current < end:
            closes.append(current)
            current += DAY
        return tuple(closes)


@dataclass(frozen=True)
class OriginSnapshot:
    origin: ForecastOrigin
    snapshot: DatasetSnapshot
    target_end: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.origin, ForecastOrigin) or not isinstance(self.snapshot, DatasetSnapshot):
            raise ValueError("Invalid origin snapshot")
        object.__setattr__(self, "target_end", utc(self.target_end))


@dataclass(frozen=True)
class LabelSnapshot:
    phase: str
    cutoff: datetime
    snapshot: DatasetSnapshot

    def __post_init__(self) -> None:
        if self.phase not in ("train", "validation", "calibration", "test") or not isinstance(self.snapshot, DatasetSnapshot):
            raise ValueError("Invalid phase label snapshot")
        object.__setattr__(self, "cutoff", utc(self.cutoff))


@dataclass(frozen=True)
class BoundForecastData:
    data: DataPlan
    task: TaskPlan
    definition: TaskDefinition
    as_of: datetime
    policy: ForecastPolicy
    origins: tuple[OriginSnapshot, ...]
    label_snapshots: tuple[LabelSnapshot, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "as_of", utc(self.as_of))
        object.__setattr__(self, "origins", tuple(self.origins))
        object.__setattr__(self, "label_snapshots", tuple(self.label_snapshots))
        if not isinstance(self.data, DataPlan) or not isinstance(self.task, TaskPlan):
            raise ValueError("Expected explicit data/task plan")
        if not isinstance(self.policy, ForecastPolicy):
            raise ValueError("Expected ForecastPolicy")
        _check_declared_calendar(self.data, self.policy)
        expected_task = TaskRequest(self.task.component.id, self.task.horizon, self.task.horizon_unit, self.policy.calendar)
        if (not isinstance(self.definition, TaskDefinition) or self.definition.request != expected_task
                or self.definition.output_kind not in ("point", "probability", "quantile")):
            raise ValueError("Task definition disagrees with requested target")
        if tuple(item.origin for item in self.origins) != self.policy.origins:
            raise ValueError("Bound origin roster differs from policy")
        if self.data.interval.end > self.as_of:
            raise ValueError("Data interval exceeds research as_of")
        if self.policy.split and self.policy.split.as_of != self.as_of:
            raise ValueError("Split cutoff differs from research as_of")
        for item in self.origins:
            origin = item.origin
            if not self.data.interval.start <= origin.close_at < self.data.interval.end or origin.decision_at > self.as_of:
                raise ValueError("Forecast origin lies outside requested interval/cutoff")
            expected_target = target_end(expected_task, origin.close_at, self.policy.schedule())
            if item.target_end != expected_target or item.target_end <= origin.decision_at:
                raise ValueError("Bound horizon endpoint differs from schedule")
            request = _origin_request(self.data, self.policy, origin)
            rows = snapshot_rows(item.snapshot, request, self.policy.closes(request.start, request.end))
            _metadata(item.snapshot, self.data)
            if self.policy.split and any(rows[(asset, origin.close_at)].available_at != origin.decision_at
                                         for asset in request.assets):
                raise ValueError("Training decision must equal origin's actual availability for this task")
        expected_phases = _label_phases(self.policy)
        if tuple((item.phase, item.cutoff) for item in self.label_snapshots) != expected_phases:
            raise ValueError("Bound label snapshot roster differs from policy")
        for item in self.label_snapshots:
            request = _label_request(self.data, self.policy, item.cutoff)
            snapshot_rows(item.snapshot, request, self.policy.closes(request.start, request.end), complete=False)
            _metadata(item.snapshot, self.data)

    def to_payload(self) -> dict[str, Any]:
        return plain(self)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "BoundForecastData":
        """Reconstruct only known immutable dataclasses from verified JSON."""
        raw = _object(payload, {"data", "task", "definition", "as_of", "policy", "origins", "label_snapshots"})
        data = _object(raw["data"], {"dataset", "interval", "assets", "features"})
        interval = _object(data["interval"], {"start", "end"})
        data_plan = DataPlan(ComponentRef(**data["dataset"]), TimeRange(_parse_time(interval["start"]),
                                                                      _parse_time(interval["end"])),
                             tuple(data["assets"]), tuple(ComponentRef(**item) for item in data["features"]))
        task = _object(raw["task"], {"component", "horizon", "horizon_unit", "price_field"})
        task_plan = TaskPlan(ComponentRef(**task["component"]), task["horizon"], task["horizon_unit"], task["price_field"])
        definition = _object(raw["definition"], {"request", "output_kind"})
        defined = TaskDefinition(TaskRequest(**definition["request"]), definition["output_kind"])
        policy = _object(raw["policy"], {"origins", "calendar", "session_closes", "split", "standardize_fields"})
        split = policy["split"]
        if split is not None:
            split = _object(split, {"train", "validation", "calibration", "test", "as_of"})
            windows = []
            for name in ("train", "validation", "calibration", "test"):
                window = _object(split[name], {"start", "end"})
                windows.append(FoldWindow(_parse_time(window["start"]), _parse_time(window["end"])))
            split = SplitSchedule(*windows, _parse_time(split["as_of"]))
        parsed_policy = ForecastPolicy(tuple(_parse_origin(item) for item in policy["origins"]),
                                       policy["calendar"], tuple(_parse_time(value) for value in policy["session_closes"]),
                                       split, tuple(policy["standardize_fields"]))
        origins = []
        for item in raw["origins"]:
            item = _object(item, {"origin", "snapshot", "target_end"})
            origins.append(OriginSnapshot(_parse_origin(item["origin"]), _parse_snapshot(item["snapshot"]),
                                        _parse_time(item["target_end"])))
        labels = []
        for item in raw["label_snapshots"]:
            item = _object(item, {"phase", "cutoff", "snapshot"})
            labels.append(LabelSnapshot(item["phase"], _parse_time(item["cutoff"]), _parse_snapshot(item["snapshot"])))
        return cls(data_plan, task_plan, defined, _parse_time(raw["as_of"]), parsed_policy, tuple(origins), tuple(labels))

    def fingerprint(self) -> str:
        # Hash actual selected immutable rows AND their provenance, so a
        # mutable source filename or unverified claimed hash is insufficient.
        return fingerprint(self)


def _object(value: Any, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError("Invalid bound forecast payload fields")
    return value


def _parse_time(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Expected timestamp string")
    return utc(datetime.fromisoformat(value))


def _parse_origin(value: Any) -> ForecastOrigin:
    raw = _object(value, {"close_at", "decision_at"})
    return ForecastOrigin(_parse_time(raw["close_at"]), _parse_time(raw["decision_at"]))


def _parse_snapshot(value: Any) -> DatasetSnapshot:
    raw = _object(value, {"request", "observations", "metadata"})
    request = _object(raw["request"], {"assets", "start", "end", "as_of", "calendar"})
    query = DataRequest(tuple(request["assets"]), _parse_time(request["start"]), _parse_time(request["end"]),
                        _parse_time(request["as_of"]), request["calendar"])
    rows = []
    for item in raw["observations"]:
        item = _object(item, {"asset", "observed_at", "available_at", "values"})
        rows.append(Observation(item["asset"], _parse_time(item["observed_at"]),
                                _parse_time(item["available_at"]), item["values"]))
    metadata = SnapshotMetadata(**raw["metadata"]) if raw["metadata"] is not None else None
    return DatasetSnapshot(query, tuple(rows), metadata)


def _check_declared_calendar(data: DataPlan, policy: ForecastPolicy) -> None:
    """Never substitute a shorter future session roster for a declared calendar."""
    declared = data.dataset.parameters.get("calendar")
    if declared is None:
        return  # A custom provider may rely on an explicit caller-supplied schedule.
    if (not isinstance(declared, Mapping) or declared.get("id") != policy.calendar
            or "closes" not in declared or not isinstance(declared["closes"], (list, tuple))):
        raise ValueError("Forecast calendar disagrees with declared dataset calendar")
    closes = tuple(_parse_time(value) for value in declared["closes"])
    if closes != policy.session_closes:
        raise ValueError("Forecast session roster differs from declared dataset calendar")


def _metadata(snapshot: DatasetSnapshot, data: DataPlan) -> None:
    metadata = snapshot.metadata
    if (metadata is None or metadata.provider_id != data.dataset.id
            or metadata.calendar != snapshot.request.calendar
            or not is_digest(metadata.source_sha256) or not is_digest(metadata.snapshot_sha256)
            or not metadata.source_revision or not metadata.license or not metadata.units):
        raise ValueError("Bound dataset requires matching snapshot provenance")
    for name in ("source_revision", "license"):
        if name in data.dataset.parameters and getattr(metadata, name) != data.dataset.parameters[name]:
            raise ValueError(f"Snapshot {name} differs from requested source")


def _origin_request(data: DataPlan, policy: ForecastPolicy, origin: ForecastOrigin) -> DataRequest:
    return DataRequest(tuple(sorted(data.assets)), data.interval.start, origin.close_at+EPSILON,
                       origin.decision_at, policy.calendar)


def _label_phases(policy: ForecastPolicy) -> tuple[tuple[str, datetime], ...]:
    if policy.split is None:
        return ()
    return (("train", policy.split.train.end), ("validation", policy.split.validation.end),
            ("calibration", policy.split.calibration.end), ("test", policy.split.as_of))


def _label_request(data: DataPlan, policy: ForecastPolicy, cutoff: datetime) -> DataRequest:
    return DataRequest(tuple(sorted(data.assets)), data.interval.start,
                       min(data.interval.end, cutoff+EPSILON), cutoff, policy.calendar)


def resolve_forecast_data(provider: DatasetProvider, data: DataPlan, task: TaskPlan,
                          task_adapter: Task, as_of: datetime, policy: ForecastPolicy) -> BoundForecastData:
    """Resolve once, before execution identity; never retain/refetch provider."""
    as_of = utc(as_of)
    if not isinstance(policy, ForecastPolicy) or not isinstance(data, DataPlan):
        raise ValueError("Expected explicit forecast policy and data plan")
    if data.interval.end > as_of or (policy.split is not None and policy.split.as_of != as_of):
        raise ValueError("Data or split cutoff differs from research as_of")
    _check_declared_calendar(data, policy)
    if not isinstance(task_adapter, Task) or (policy.split and not isinstance(task_adapter, LabelTask)):
        raise ValueError("Expected task adapter with label support for training")
    request = TaskRequest(task.component.id, task.horizon, task.horizon_unit, policy.calendar)
    defined = task_adapter.define(request)
    origins = []
    for origin in policy.origins:
        if not data.interval.start <= origin.close_at < data.interval.end or origin.decision_at > as_of:
            raise ValueError("Forecast origin lies outside requested interval/cutoff")
        end = target_end(request, origin.close_at, policy.schedule())
        if end is None or end <= origin.decision_at:
            raise ValueError("Missing future horizon endpoint")
        query = _origin_request(data, policy, origin)
        snapshot, _ = fetch_snapshot(provider, query, policy.closes(query.start, query.end))
        origins.append(OriginSnapshot(origin, snapshot, end))
    labels = []
    for phase, cutoff in _label_phases(policy):
        if cutoff > as_of:
            raise ValueError("Label evidence cutoff exceeds research as_of")
        query = _label_request(data, policy, cutoff)
        snapshot, _ = fetch_snapshot(provider, query, policy.closes(query.start, query.end), complete=False)
        labels.append(LabelSnapshot(phase, cutoff, snapshot))
    return BoundForecastData(data, task, defined, as_of, policy, tuple(origins), tuple(labels))


def materialize_origins(bound: BoundForecastData, features: Iterable[Feature]) -> tuple[InferenceContext, ...]:
    """Build each vector only from that origin's immutable snapshot."""
    plugins = tuple(features)
    contexts = []
    for item in bound.origins:
        request = _origin_request(bound.data, bound.policy, item.origin)
        rows = snapshot_rows(item.snapshot, request, bound.policy.closes(request.start, request.end))
        history = compose_features(rows, plugins, item.origin.decision_at)
        assets = tuple(sorted(bound.data.assets))
        contexts.append(origin_context(bound.definition, item.origin.decision_at, history,
                                       {asset: item.target_end for asset in assets},
                                       source_closes={asset: item.origin.close_at for asset in assets}))
    return tuple(contexts)


def materialize_sequence_origins(bound: BoundForecastData, features: Iterable[Feature]) -> tuple[InferenceContext, ...]:
    """Preserve full causal history for sequence inference, never for tabular fit."""
    if bound.policy.split is not None:
        raise ValueError("Sequence inference requires label-free bound data")
    plugins = tuple(features)
    result = []
    for item in bound.origins:
        request = _origin_request(bound.data, bound.policy, item.origin)
        rows = snapshot_rows(item.snapshot, request, bound.policy.closes(request.start, request.end))
        history = compose_features(rows, plugins, item.origin.decision_at)
        assets = tuple(sorted(bound.data.assets))
        ends = {asset: item.target_end for asset in assets}
        # Validate exact current-close coverage without reducing the sequence.
        origin_context(bound.definition, item.origin.decision_at, history, ends,
                       source_closes={asset: item.origin.close_at for asset in assets})
        result.append(InferenceContext(item.origin.decision_at, bound.definition, history, ends))
    return tuple(result)


def settled_labels(bound: BoundForecastData, task: LabelTask) -> tuple[SettledLabel, ...]:
    """Construct phase-eligible labels independently; no feature or model access.

    Origin price is read from its own historical snapshot, not a retrospectively
    revised final table. Future price is read only from that phase's cutoff
    snapshot. Missing endpoints remain pending.
    """
    split = bound.policy.split
    if split is None:
        raise ValueError("Inference data contains no label evidence")
    if task.define(bound.definition.request) != bound.definition:
        raise ValueError("Task adapter differs from bound task")
    cutoff_by_phase = {item.phase: item for item in bound.label_snapshots}
    windows = {name: getattr(split, name) for name in ("train", "validation", "calibration", "test")}
    target_rows = {phase: {(row.asset, row.observed_at): row for row in item.snapshot.observations}
                   for phase, item in cutoff_by_phase.items()}
    result = []
    for item in bound.origins:
        origin = item.origin
        phase = next((name for name, window in windows.items() if window.contains(origin.decision_at)), None)
        if phase is None:
            continue
        cutoff = cutoff_by_phase[phase].cutoff
        if phase != "test" and item.target_end >= cutoff:
            continue  # Purge by endpoint, independent of label values.
        original_rows = {(row.asset, row.observed_at): row for row in item.snapshot.observations}
        for asset in sorted(bound.data.assets):
            start = original_rows[(asset, origin.close_at)]
            end = target_rows[phase].get((asset, item.target_end))
            if end is None:
                continue
            labels = task.labels(bound.definition.request, (start, end), cutoff,
                                 calendar=bound.policy.schedule(), price_field=bound.task.price_field)
            if len(labels) != 1:
                raise ValueError("Expected one label for each exact settled endpoint")
            label = labels[0]
            if (label.asset, label.origin_at, label.target_end) != (asset, origin.decision_at, item.target_end):
                raise ValueError("Label origin/horizon does not match bound source")
            result.append(label)
    return tuple(result)
