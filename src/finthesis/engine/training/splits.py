"""Chronological, purged point-in-time folds and sealed evaluation evidence.

This runtime accepts explicit label-free origin contexts; upstream data/feature
materialization must construct each from that origin's as-of snapshot, never
from a hindsight-computed full-history feature table. Only the latest eligible
asset vector is materialized at its decision instant for the initial tabular
training contract. Sequence models may use separately constructed historical
context windows in a later adapter.

The evaluation seal is a data-flow boundary, not an in-process Python security
sandbox: models receive TrainingContext or InferenceContext, never the seal.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from statistics import fmean, pstdev
from types import MappingProxyType
from typing import Iterable, Literal, Mapping, Protocol

from ...core.contracts import (
    EvaluationContext, FeatureBatch, InferenceContext, Observation, ObservationContext,
    PredictionBatch, SettledLabel, TaskDefinition, TrainingContext,
)

Phase = Literal["validation", "calibration", "test"]
Key = tuple[str, datetime, datetime]


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Expected timezone-aware instant")
    return value.astimezone(timezone.utc)


def _finite(value: object) -> float:
    try:
        valid = not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Expected finite numeric feature/label value")
    return float(value)


@dataclass(frozen=True)
class FoldWindow:
    """Half-open range of decision instants, independent of market calendar."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _utc(self.start))
        object.__setattr__(self, "end", _utc(self.end))
        if self.start >= self.end:
            raise ValueError("Expected fold start < end")

    def contains(self, instant: datetime) -> bool:
        return self.start <= instant < self.end


@dataclass(frozen=True)
class SplitSchedule:
    """A single walk-forward fold; repeat with independently advanced windows.

    Training/validation/calibration targets must end strictly before their
    own window end and settle by that cutoff. Test targets may mature after
    the final decision window, up to the explicit research as-of cutoff.
    """

    train: FoldWindow
    validation: FoldWindow
    calibration: FoldWindow
    test: FoldWindow
    as_of: datetime

    def __post_init__(self) -> None:
        windows = (self.train, self.validation, self.calibration, self.test)
        if any(not isinstance(window, FoldWindow) for window in windows):
            raise ValueError("Expected explicit fold windows")
        if any(a.end > b.start for a, b in zip(windows, windows[1:])):
            raise ValueError("Fold windows overlap or are not chronological")
        object.__setattr__(self, "as_of", _utc(self.as_of))
        if self.test.end > self.as_of:
            raise ValueError("Test decision window extends after research cutoff")


def walk_forward_schedules(origin_instants: Iterable[datetime], *, train_size: int,
                           validation_size: int, calibration_size: int, test_size: int,
                           step: int, as_of: datetime, expanding: bool = True
                           ) -> tuple[SplitSchedule, ...]:
    """Build count-based folds from an explicit ordered decision calendar.

    Window boundaries use the actual supplied origin instants, not guessed
    calendar days. The final window ends at as_of if no next origin exists.
    """
    times=tuple(_utc(at) for at in origin_instants)
    if not times or any(a>=b for a,b in zip(times,times[1:])):
        raise ValueError("Expected unique chronological decision instants")
    if any(type(size) is not int or size<1 for size in
           (train_size,validation_size,calibration_size,test_size,step)) or type(expanding) is not bool:
        raise ValueError("Expected positive fold sizes/step and explicit expanding flag")
    as_of=_utc(as_of)
    if times[-1]>=as_of:
        raise ValueError("Last origin must precede explicit as_of")
    total=train_size+validation_size+calibration_size+test_size
    schedules=[]
    for offset in range(0,len(times)-total+1,step):
        a=offset+train_size
        b=a+validation_size
        c=b+calibration_size
        d=c+test_size
        end=times[d] if d<len(times) else as_of
        schedules.append(SplitSchedule(FoldWindow(times[0 if expanding else offset],times[a]),
            FoldWindow(times[a],times[b]),FoldWindow(times[b],times[c]),FoldWindow(times[c],end),as_of))
    if not schedules:
        raise ValueError("Insufficient origins for one complete walk-forward fold")
    return tuple(schedules)


class FittedTransform(Protocol):
    """Unsupervised transform fitted on eligible training vectors only.

    State must support defensive deepcopy; each transform invocation receives
    an independent copy of fitted training state. Implementations must be
    observationally pure (no mutable instance/global state, external I/O or
    side effects); defensive copying is not a sandbox for untrusted plugins.
    """

    def fit(self, training: FeatureBatch) -> object: ...
    def transform(self, state: object, context: ObservationContext) -> FeatureBatch: ...


@dataclass(frozen=True)
class StandardizationState:
    fields: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]

    def __post_init__(self) -> None:
        fields=tuple(self.fields)
        means=tuple(self.means)
        scales=tuple(self.scales)
        if (isinstance(self.fields,str) or not fields
                or any(not isinstance(name,str) or not name.strip() for name in fields)
                or len(set(fields))!=len(fields) or len(means)!=len(fields) or len(scales)!=len(fields)):
            raise ValueError("Standardization state dimensions must match unique fields")
        means=tuple(_finite(value) for value in means)
        scales=tuple(_finite(value) for value in scales)
        if any(scale<=0 for scale in scales):
            raise ValueError("Standardization scales must be finite and positive")
        object.__setattr__(self,"fields",fields)
        object.__setattr__(self,"means",means)
        object.__setattr__(self,"scales",scales)


@dataclass(frozen=True)
class Standardize:
    """Reference population-z-score transform; constant fields use scale one."""

    fields: tuple[str, ...]

    def __post_init__(self) -> None:
        fields = tuple(self.fields)
        if (isinstance(self.fields, str) or not fields
                or any(not isinstance(name, str) or not name.strip() for name in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError("Expected nonempty unique standardization fields")
        object.__setattr__(self, "fields", fields)

    def fit(self, training: FeatureBatch) -> StandardizationState:
        if not training.rows:
            raise ValueError("Cannot fit transform without eligible training features")
        columns = []
        for field in self.fields:
            if any(field not in row.values for row in training.rows):
                raise ValueError(f"Missing standardization field {field!r}")
            columns.append([_finite(row.values[field]) for row in training.rows])
        means = tuple(_finite(fmean(column)) for column in columns)
        scales = tuple(_finite(pstdev(column)) or 1.0 for column in columns)
        return StandardizationState(self.fields, means, scales)

    def transform(self, state: object, context: ObservationContext) -> FeatureBatch:
        if not isinstance(state, StandardizationState) or state.fields != self.fields:
            raise ValueError("Standardization state does not match transform")
        result = []
        for row in context.observations:
            values = dict(row.values)
            for field, mean, scale in zip(state.fields, state.means, state.scales):
                if field not in values:
                    raise ValueError(f"Missing standardization field {field!r}")
                values[field] = _finite((_finite(values[field])-mean)/scale)
            result.append(Observation(row.asset,row.observed_at,row.available_at,values))
        return FeatureBatch(tuple(result))


def origin_context(task: TaskDefinition, origin_at: datetime, history: FeatureBatch,
                   target_ends: Mapping[str, datetime], *,
                   source_closes: Mapping[str, datetime] | None = None) -> InferenceContext:
    """Materialize current per-asset features from an already PIT-bounded history.

    Each target's latest eligible source observation is used. If source_closes
    is supplied, the latest timestamp must exactly match that scheduled close,
    so a missing current bar cannot silently become a stale vector. Source keys
    are retained in the input history; output is indexed by *decision instant*
    for an exact training-label join. No label parameter exists.
    """
    if not isinstance(task, TaskDefinition) or not isinstance(history, FeatureBatch):
        raise ValueError("Expected TaskDefinition and label-free FeatureBatch")
    context = InferenceContext(origin_at,task,history,target_ends)
    if not context.target_ends:
        raise ValueError("Expected at least one explicit forecast target")
    requested = set(context.target_ends)
    closes = None if source_closes is None else {asset:_utc(at) for asset,at in source_closes.items()}
    if closes is not None and set(closes) != requested:
        raise ValueError("Source close scope differs from target assets")
    rows: dict[tuple[str, datetime], dict[str, float]] = {}
    for observation in context.features.rows:
        if not isinstance(observation.asset,str) or not observation.asset.strip() or not observation.values:
            raise ValueError("Invalid feature observation")
        key = observation.asset, observation.observed_at
        values = rows.setdefault(key,{})
        for field,value in observation.values.items():
            if not isinstance(field,str) or not field.strip():
                raise ValueError("Invalid feature field")
            # Different feature plugins may contribute disjoint fields at
            # one source timestamp; an exact duplicate value is harmless.
            numeric = _finite(value)
            if field in values and values[field] != numeric:
                raise ValueError("Conflicting feature field at origin")
            values[field]=numeric
    vectors=[]
    for asset in sorted(requested):
        candidates=[at for name,at in rows if name==asset]
        if not candidates:
            raise ValueError(f"Missing feature vector for {asset}")
        at=max(candidates)
        if closes is not None and at != closes[asset]:
            raise ValueError(f"Stale or missing scheduled close for {asset}")
        vectors.append(Observation(asset,context.origin_at,context.origin_at, rows[asset,at]))
    return InferenceContext(context.origin_at,task,FeatureBatch(tuple(vectors)),context.target_ends)


def _keys(contexts: Iterable[InferenceContext]) -> tuple[Key, ...]:
    return tuple((asset,ctx.origin_at,target) for ctx in contexts
                 for asset,target in sorted(ctx.target_ends.items()))


def _label_key(label: SettledLabel) -> Key:
    return label.asset,label.origin_at,label.target_end


def _prediction_key(prediction) -> Key:
    return prediction.asset,prediction.origin_at,prediction.target_end


@dataclass(frozen=True)
class SplitInputs:
    """The only objects that should be passed to model/transform code."""

    training: TrainingContext
    validation: tuple[InferenceContext, ...]
    calibration: tuple[InferenceContext, ...]
    test: tuple[InferenceContext, ...]
    transform_state: object = field(default=None, repr=False, compare=False)
    purged_training_targets: int = 0
    purged_validation_targets: int = 0
    purged_calibration_targets: int = 0


@dataclass(frozen=True)
class EvaluationSlice:
    context: EvaluationContext
    pending: tuple[Key, ...]


class SealedEvaluation:
    """Held labels revealed only as matched settled evaluation evidence.

    The prediction batch must cover the *predeclared* phase cohort exactly;
    future/unsettled labels remain pending rather than entering evaluation.
    Never pass this object, or the owning split bundle, to a model.
    """

    __slots__ = ("__expected","__labels","__cutoffs","__task")

    def __init__(self, expected: Mapping[Phase, tuple[Key, ...]], labels: Mapping[Key, SettledLabel],
                 cutoffs: Mapping[Phase, datetime], task: TaskDefinition):
        self.__task=task
        self.__expected=MappingProxyType(dict(expected))
        self.__labels=MappingProxyType(dict(labels))
        self.__cutoffs=MappingProxyType(dict(cutoffs))

    def evaluate(self, phase: Phase, predictions: PredictionBatch, *, as_of: datetime | None = None
                 ) -> EvaluationSlice:
        if phase not in self.__expected or not isinstance(predictions, PredictionBatch):
            raise ValueError("Expected held-out phase and PredictionBatch")
        cutoff=self.__cutoffs[phase] if as_of is None else _utc(as_of)
        if cutoff > self.__cutoffs[phase]:
            raise ValueError("Evaluation cutoff exceeds phase authorization")
        expected=self.__expected[phase]
        indexed={_prediction_key(row):row for row in predictions.rows}
        if len(indexed)!=len(predictions.rows) or set(indexed)!=set(expected):
            raise ValueError("Prediction cohort differs from sealed phase")
        if any(origin > cutoff for _,origin,_ in expected):
            raise ValueError("Predictions originate after evaluation cutoff")
        kind=self.__task.output_kind
        for prediction in predictions.rows:
            if kind in ("point","probability"):
                if prediction.quantiles:
                    raise ValueError("Scalar prediction cannot include quantiles")
                value=_finite(prediction.value)
                if kind=="probability" and not 0<=value<=1:
                    raise ValueError("Invalid probability prediction")
            elif kind=="quantile":
                if prediction.value is not None or not prediction.quantiles:
                    raise ValueError("Expected quantile prediction")
                quantiles=sorted((_finite(q),_finite(v)) for q,v in prediction.quantiles.items())
                if any(not 0<q<1 for q,_ in quantiles) or any(a[1]>b[1] for a,b in zip(quantiles,quantiles[1:])):
                    raise ValueError("Invalid quantile prediction")
            else:
                raise ValueError("Unknown prediction output kind")
        matched=[]
        pending=[]
        for key in expected:
            label=self.__labels.get(key)
            if label is None or label.settled_at>cutoff:
                pending.append(key)
            else:
                _validate_label(label,self.__task)
                matched.append(label)
        return EvaluationSlice(EvaluationContext(cutoff,
            PredictionBatch(tuple(indexed[_label_key(label)] for label in matched)),tuple(matched)),
            tuple(pending))


@dataclass(frozen=True)
class SplitBundle:
    inputs: SplitInputs
    evaluation: SealedEvaluation = field(repr=False, compare=False)


def _validate_label(label: SettledLabel, task: TaskDefinition) -> None:
    _finite(label.value)
    if task.output_kind=="probability" and label.value not in (0,1):
        raise ValueError("Probability task requires binary labels")


def _subset(context: InferenceContext, assets: set[str]) -> InferenceContext:
    return InferenceContext(context.origin_at,context.task,
        FeatureBatch(tuple(row for row in context.features.rows if row.asset in assets)),
        {asset:context.target_ends[asset] for asset in sorted(assets)})


def _copy_state(state: object) -> object:
    try:
        return deepcopy(state)
    except Exception as error:
        raise ValueError("Fitted transform state must support defensive deepcopy") from error


def _apply(transform: FittedTransform, state: object, context: InferenceContext) -> InferenceContext:
    before=context.features.rows
    after=transform.transform(_copy_state(state),ObservationContext(context.origin_at,before))
    if not isinstance(after,FeatureBatch):
        raise ValueError("Expected FeatureBatch from fitted transform")
    # A transform may change features, never asset/time/availability identity.
    old={(row.asset,row.observed_at,row.available_at) for row in before}
    new={(row.asset,row.observed_at,row.available_at) for row in after.rows}
    if len(new)!=len(after.rows) or old!=new:
        raise ValueError("Fitted transform changed point-in-time vector identities")
    for row in after.rows:
        if not row.values or any(not isinstance(field,str) or not field.strip() for field in row.values):
            raise ValueError("Invalid transformed feature fields")
        for value in row.values.values():
            _finite(value)
    return InferenceContext(context.origin_at,context.task,after,context.target_ends)


def prepare_splits(schedule: SplitSchedule, task: TaskDefinition,
                   origins: Iterable[InferenceContext], labels: Iterable[SettledLabel],
                   *, transform: FittedTransform | None = None) -> SplitBundle:
    """Split explicit PIT origins, purge overlap, fit transform, seal labels.

    Prediction cohort selection is independent of held label values and
    settlement: known exact horizon endpoints determine purge. Fit cutoff is
    train.end; only settled train labels and their exact vectors enter fit.
    """
    if not isinstance(schedule,SplitSchedule) or not isinstance(task,TaskDefinition):
        raise ValueError("Expected split schedule and task definition")
    windows={name:getattr(schedule,name) for name in ("train","validation","calibration","test")}
    by_phase={name:[] for name in windows}
    seen=set()
    purged={name:0 for name in windows}
    for context in origins:
        if not isinstance(context,InferenceContext) or context.task!=task:
            raise ValueError("Origin context must match task")
        phase=next((name for name,window in windows.items() if window.contains(context.origin_at)),None)
        if phase is None:
            continue
        if context.origin_at in seen:
            raise ValueError("Duplicate forecast origin; group target assets in one context")
        seen.add(context.origin_at)
        # Re-materialize explicit, label-free vectors at the origin, not fit cutoff.
        context=origin_context(task,context.origin_at,context.features,context.target_ends)
        assets={asset for asset,target in context.target_ends.items()
                if phase=="test" or target<windows[phase].end}
        purged[phase]+=len(context.target_ends)-len(assets)
        if assets:
            by_phase[phase].append(_subset(context,assets))
    for phase in by_phase:
        by_phase[phase].sort(key=lambda context:context.origin_at)
        if not by_phase[phase]:
            raise ValueError(f"No nonoverlapping forecast origins for {phase} fold")
    expected={phase:_keys(contexts) for phase,contexts in by_phase.items()}
    all_expected={key for keys in expected.values() for key in keys}
    origin_targets={(a,o):t for a,o,t in all_expected}
    indexed={}
    seen_labels=set()
    for label in labels:
        if not isinstance(label,SettledLabel):
            raise ValueError("Expected SettledLabel")
        key=_label_key(label)
        if key in seen_labels:
            raise ValueError("Duplicate settled label index")
        seen_labels.add(key)
        if (label.asset,label.origin_at) in origin_targets and origin_targets[label.asset,label.origin_at]!=label.target_end:
            raise ValueError("Label target endpoint disagrees with forecast origin")
        if key in all_expected:
            # Index held evidence without inspecting values. Its numeric
            # contents are validated only after predictions are supplied.
            indexed[key]=label
    train_contexts=[]
    train_labels=[]
    for context in by_phase["train"]:
        assets=set()
        for asset,target in sorted(context.target_ends.items()):
            label=indexed.get((asset,context.origin_at,target))
            if label is None or label.settled_at>schedule.train.end:
                purged["train"]+=1
            else:
                _validate_label(label,task)
                assets.add(asset)
                train_labels.append(label)
        if assets:
            train_contexts.append(_subset(context,assets))
    if not train_labels:
        raise ValueError("No settled, nonoverlapping training labels")
    train_rows=FeatureBatch(tuple(row for context in train_contexts for row in context.features.rows))
    # Keep the canonical fitted state detached from any mutable state retained
    # by the transform implementation. Held-out invocations receive copies.
    state=_copy_state(transform.fit(train_rows)) if transform is not None else None
    if transform is not None:
        train_contexts=[_apply(transform,state,context) for context in train_contexts]
        for phase in ("validation","calibration","test"):
            by_phase[phase]=[_apply(transform,state,context) for context in by_phase[phase]]
    training=TrainingContext(schedule.train.end,task,
        FeatureBatch(tuple(row for context in train_contexts for row in context.features.rows)),tuple(train_labels))
    inputs=SplitInputs(training,tuple(by_phase["validation"]),tuple(by_phase["calibration"]),
                       tuple(by_phase["test"]),state,purged["train"],purged["validation"],purged["calibration"])
    held={phase:expected[phase] for phase in ("validation","calibration","test")}
    held_keys={key for keys in held.values() for key in keys}
    evidence=SealedEvaluation(held,{key:label for key,label in indexed.items() if key in held_keys},
        {"validation":schedule.validation.end,"calibration":schedule.calibration.end,"test":schedule.as_of},task)
    return SplitBundle(inputs,evidence)
