"""Small reference models for settled return/direction research.

No model fetches market data or constructs targets. A forecast always uses
the caller-resolved target end. Historical mean is per asset; persistence
predicts a zero log return or a neutral 0.5 probability of a positive return.
"""

from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite
from numbers import Real
from types import MappingProxyType
from typing import ClassVar, Mapping

from ...core.contracts import (
    ComponentManifest, InferenceContext, Prediction, PredictionBatch,
    SettledLabel, TaskDefinition, TrainingContext,
)

SUPPORTED_TASKS = (
    ("finthesis/log-return", "point"),
    ("finthesis/direction-up", "probability"),
)


@dataclass(frozen=True)
class ModelMetadata:
    manifest: ComponentManifest
    feature_fields: tuple[str, ...]
    supported_tasks: tuple[tuple[str, str], ...] = SUPPORTED_TASKS
    fit_required: bool = True


def validate_task(task: TaskDefinition) -> None:
    if (task.request.target, task.output_kind) not in SUPPORTED_TASKS:
        raise ValueError("Unsupported task/output combination")


def finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Expected finite numeric {field}")
    return float(value)


def training_labels(context: TrainingContext) -> tuple[SettledLabel, ...]:
    validate_task(context.task)
    if not context.labels:
        raise ValueError("No settled training labels")
    labels = sorted(context.labels, key=lambda row: (row.asset, row.origin_at))
    seen = set()
    for label in labels:
        key = label.asset, label.origin_at
        if not label.asset or key in seen:
            raise ValueError("Empty asset or duplicate training label")
        seen.add(key)
        value = finite_number(label.value, "training label")
        if context.task.output_kind == "probability" and value not in (0.0, 1.0):
            raise ValueError("Direction labels must be 0 or 1")
    return tuple(labels)


def validate_inference(context: InferenceContext) -> None:
    validate_task(context.task)
    if not context.target_ends:
        raise ValueError("Explicit target_ends required for inference")
    feature_assets = {row.asset for row in context.features.rows}
    if feature_assets - set(context.target_ends):
        raise ValueError("Missing explicit target_end for feature asset")


def validate_state(task: TaskDefinition, cutoff: datetime, context: InferenceContext) -> None:
    if task != context.task:
        raise ValueError("Model state task does not match inference task")
    if cutoff > context.origin_at:
        raise ValueError("Model state fit cutoff follows forecast origin")


def prediction(context: InferenceContext, asset: str, value: object) -> Prediction:
    value = finite_number(value, "prediction")
    if context.task.output_kind == "probability" and not 0.0 <= value <= 1.0:
        raise ValueError("Probability prediction must lie in [0, 1]")
    return Prediction(asset, context.origin_at, context.target_ends[asset], value=value)


class Persistence:
    manifest: ClassVar[ComponentManifest] = ComponentManifest(
        id="finthesis/persistence", family="model", version="0.1.0",
        description="Zero log-return or neutral direction baseline", license="MIT",
        capabilities=("point", "probability", "inference-only"),
    )
    metadata = ModelMetadata(manifest, (), fit_required=False)

    def predict(self, state: None, context: InferenceContext) -> PredictionBatch:
        validate_inference(context)
        if state is not None:
            raise ValueError("Persistence does not accept fitted state")
        value = 0.0 if context.task.output_kind == "point" else 0.5
        return PredictionBatch(tuple(prediction(context, asset, value)
                                     for asset in sorted(context.target_ends)))


@dataclass(frozen=True)
class MeanState:
    task: TaskDefinition
    cutoff: datetime
    means: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "means", MappingProxyType(dict(self.means)))


class HistoricalMean:
    manifest: ClassVar[ComponentManifest] = ComponentManifest(
        id="finthesis/historical-mean", family="model", version="0.1.0",
        description="Per-asset mean settled target", license="MIT",
        capabilities=("point", "probability", "trainable"),
    )
    metadata = ModelMetadata(manifest, ())

    def fit(self, context: TrainingContext) -> MeanState:
        by_asset: dict[str, list[float]] = {}
        for label in training_labels(context):
            by_asset.setdefault(label.asset, []).append(float(label.value))
        means = {asset: fsum(value / len(values) for value in values)
                 for asset, values in by_asset.items()}
        return MeanState(context.task, context.cutoff, means)

    def predict(self, state: MeanState, context: InferenceContext) -> PredictionBatch:
        validate_inference(context)
        if not isinstance(state, MeanState):
            raise ValueError("HistoricalMean requires fitted MeanState")
        validate_state(state.task, state.cutoff, context)
        rows = []
        for asset in sorted(context.target_ends):
            if asset not in state.means:
                raise ValueError(f"No settled history for {asset}")
            rows.append(prediction(context, asset, state.means[asset]))
        return PredictionBatch(tuple(rows))
