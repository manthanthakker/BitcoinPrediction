"""Pure prediction handling over label-free historical/offline origin contexts."""

from math import isfinite
from numbers import Real
from typing import Iterable

from ...core.contracts import (
    InferenceContext, Model, ObservationContext, PredictionBatch,
)
from ...core.research_spec import ComponentRef, TaskPlan
from ..training.checkpoints import Checkpoint, CheckpointCodec, check_model
from ..training.materialize import fingerprint
from ..training.splits import Standardize


def _finite(value: object) -> bool:
    try:
        return not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
    except OverflowError:
        return False


def validate_predictions(context: InferenceContext, predictions: PredictionBatch) -> None:
    """Validate exact asset/origin/target cohort and declared output shape."""
    if not isinstance(predictions, PredictionBatch):
        raise ValueError("Model must return PredictionBatch")
    expected = {(asset, context.origin_at, end) for asset, end in context.target_ends.items()}
    actual = {(row.asset, row.origin_at, row.target_end) for row in predictions.rows}
    if not expected or len(actual) != len(predictions.rows) or actual != expected:
        raise ValueError("Prediction cohort differs from requested origins/targets")
    for row in predictions.rows:
        kind = context.task.output_kind
        if kind in ("point", "probability"):
            if row.quantiles or not _finite(row.value):
                raise ValueError("Expected finite scalar prediction")
            if kind == "probability" and not 0 <= row.value <= 1:
                raise ValueError("Probability prediction outside [0, 1]")
        elif kind == "quantile":
            if row.value is not None or not row.quantiles:
                raise ValueError("Expected quantile prediction")
            if any(not _finite(q) or not _finite(value) or not 0 < q < 1
                   for q, value in row.quantiles.items()):
                raise ValueError("Invalid quantile prediction")
            ordered = sorted(row.quantiles.items())
            if any(a[1] > b[1] for a, b in zip(ordered, ordered[1:])):
                raise ValueError("Crossing prediction quantiles")
        else:
            raise ValueError("Unsupported task output kind")


def check_inference_request(model: Model, model_ref: ComponentRef, task: TaskPlan,
                            contexts: Iterable[InferenceContext], *,
                            checkpoint: Checkpoint | None = None,
                            codec: CheckpointCodec | None = None,
                            feature_refs: Iterable[ComponentRef] | None = None) -> tuple[InferenceContext, ...]:
    """Validate whole-run compatibility before reporting per-origin failures."""
    check_model(model, model_ref)
    if not isinstance(model, Model):
        raise ValueError("Expected inference model")
    manifest = model.manifest
    if checkpoint is None and "trainable" in manifest.capabilities:
        raise ValueError("Trainable model requires explicit checkpoint")
    if checkpoint is not None and "inference-only" in manifest.capabilities:
        raise ValueError("Inference-only model does not accept checkpoint")
    if checkpoint is not None and (feature_refs is None or fingerprint(tuple(feature_refs)) != checkpoint.feature_recipe_sha256):
        raise ValueError("Checkpoint feature recipe differs from inference")
    contexts = tuple(contexts)
    if not contexts:
        raise ValueError("At least one forecast context required")
    if any(not isinstance(context, InferenceContext) or context.task != contexts[0].task for context in contexts):
        raise ValueError("Expected homogeneous label-free inference task contexts")
    if any(a.origin_at >= b.origin_at for a, b in zip(contexts, contexts[1:])):
        raise ValueError("Forecast contexts must be unique and chronological")
    for context in contexts:
        request = context.task.request
        if (request.target, request.horizon, request.horizon_unit) != (
                task.component.id, task.horizon, task.horizon_unit):
            raise ValueError("Inference task differs from requested task plan")
    if checkpoint is not None:
        checkpoint.restore(model_ref, task, contexts[0].task, contexts[0].origin_at, codec)
    return contexts


def predict_origins(model: Model, model_ref: ComponentRef, task: TaskPlan,
                    contexts: Iterable[InferenceContext], *,
                    checkpoint: Checkpoint | None = None,
                    codec: CheckpointCodec | None = None,
                    feature_refs: Iterable[ComponentRef] | None = None) -> PredictionBatch:
    """Never fit or build labels. A checkpoint restores the train-only transform."""
    contexts = check_inference_request(model, model_ref, task, contexts, checkpoint=checkpoint,
                                       codec=codec, feature_refs=feature_refs)
    result = []
    for context in contexts:
        if not isinstance(context, InferenceContext) or hasattr(context, "labels"):
            raise ValueError("Expected label-free InferenceContext")
        request = context.task.request
        if (request.target, request.horizon, request.horizon_unit) != (
                task.component.id, task.horizon, task.horizon_unit):
            raise ValueError("Inference task differs from requested task plan")
        state = None
        if checkpoint is not None:
            state = checkpoint.restore(model_ref, task, context.task, context.origin_at, codec)
            if checkpoint.transform_state is not None:
                transform = Standardize(checkpoint.transform_state.fields)
                batch = transform.transform(checkpoint.transform_state,
                                            ObservationContext(context.origin_at, context.features.rows))
                context = InferenceContext(context.origin_at, context.task, batch, context.target_ends)
        batch = model.predict(state, context)
        validate_predictions(context, batch)
        result.extend(sorted(batch.rows, key=lambda row: row.asset))
    return PredictionBatch(tuple(result))
