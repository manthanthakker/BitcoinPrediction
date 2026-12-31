"""Versioned, non-executable checkpoint metadata and trusted JSON codecs.

The reference HistoricalMean state has a safe native JSON representation.
Opaque third-party estimators (e.g. sklearn forest objects) need an explicitly
reviewed safe codec before durable checkpoint reuse; no pickle fallback.
"""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Protocol

from ...components.models.baselines import MeanState
from ...core.contracts import ComponentManifest, InferenceContext, SettledLabel, TaskDefinition, TrainableModel
from ...core.research_spec import ComponentRef, TaskPlan
from .materialize import (
    BoundForecastData, canonical_json, fingerprint, is_digest, utc,
)
from .splits import StandardizationState, Standardize, prepare_splits

CODEC_ID = "finthesis/historical-mean-json"
CODEC_VERSION = 1


def _number(value: object) -> float:
    try:
        valid = type(value) in (float, int) and isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Checkpoint requires finite numeric values")
    return float(value)


def _freeze(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return _number(value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Checkpoint keys must be strings")
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    raise ValueError("Checkpoint codec must return plain JSON data")


def same_ref(left: ComponentRef, right: ComponentRef) -> bool:
    return canonical_json(left) == canonical_json(right)


def check_model(model: object, ref: ComponentRef) -> None:
    manifest = getattr(model, "manifest", None)
    if (not isinstance(manifest, ComponentManifest) or (manifest.family, manifest.id, manifest.version)
            != (ref.kind, ref.id, ref.version)):
        raise ValueError("Trusted model instance differs from requested reference")
    # Reference configurable models expose their constructor config directly;
    # this check prevents a caller using a differently configured instance.
    for name, expected in ref.parameters.items():
        if not hasattr(model, name) or canonical_json(getattr(model, name)) != canonical_json(expected):
            raise ValueError(f"Trusted model parameter differs: {name}")


class CheckpointCodec(Protocol):
    id: str
    version: int
    model_id: str
    model_version: str

    def encode(self, state: object, task: TaskDefinition, cutoff: datetime) -> Mapping[str, Any]: ...
    def decode(self, payload: Mapping[str, Any], task: TaskDefinition, cutoff: datetime) -> object: ...


class HistoricalMeanCodec:
    id = CODEC_ID
    version = CODEC_VERSION
    model_id = "finthesis/historical-mean"
    model_version = "0.1.0"

    def encode(self, state: object, task: TaskDefinition, cutoff: datetime) -> Mapping[str, Any]:
        if not isinstance(state, MeanState) or state.task != task or state.cutoff != cutoff:
            raise ValueError("HistoricalMean checkpoint state disagrees with fitted task/cutoff")
        payload = {"means": dict(state.means)}
        self.decode(payload, task, cutoff)
        return payload

    def decode(self, payload: Mapping[str, Any], task: TaskDefinition, cutoff: datetime) -> MeanState:
        if (not isinstance(payload, Mapping) or set(payload) != {"means"}
                or not isinstance(payload["means"], Mapping) or not payload["means"]):
            raise ValueError("Invalid HistoricalMean JSON checkpoint")
        means = {}
        for asset, value in payload["means"].items():
            if not isinstance(asset, str) or not asset.strip():
                raise ValueError("Invalid checkpoint asset")
            mean = _number(value)
            if task.output_kind == "probability" and not 0 <= mean <= 1:
                raise ValueError("Invalid stored probability")
            means[asset] = mean
        return MeanState(task, utc(cutoff), means)


@dataclass(frozen=True)
class Checkpoint:
    model: ComponentRef
    task: TaskPlan
    definition: TaskDefinition
    fit_cutoff: datetime
    codec_id: str
    codec_version: int
    state: Mapping[str, Any]
    dataset_sha256: str
    training_sha256: str
    feature_recipe_sha256: str
    spec_sha256: str
    plan_sha256: str
    code_sha256: str
    training_count: int
    transform_state: StandardizationState | None = None
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported checkpoint schema version")
        if not isinstance(self.model, ComponentRef) or self.model.kind != "model":
            raise ValueError("Expected model reference")
        if not isinstance(self.task, TaskPlan) or not isinstance(self.definition, TaskDefinition):
            raise ValueError("Expected checkpoint task")
        request = self.definition.request
        if (request.target, request.horizon, request.horizon_unit) != (
                self.task.component.id, self.task.horizon, self.task.horizon_unit):
            raise ValueError("Checkpoint task definition differs from task plan")
        object.__setattr__(self, "fit_cutoff", utc(self.fit_cutoff))
        if (not isinstance(self.codec_id, str) or not self.codec_id.strip()
                or type(self.codec_version) is not int or self.codec_version < 1):
            raise ValueError("Explicit checkpoint codec identity required")
        if not isinstance(self.state, Mapping):
            raise ValueError("Checkpoint state must be a JSON object")
        object.__setattr__(self, "state", _freeze(self.state))
        if any(not is_digest(getattr(self, name)) for name in (
            "dataset_sha256", "training_sha256", "feature_recipe_sha256", "spec_sha256", "plan_sha256", "code_sha256",
        )):
            raise ValueError("Checkpoint requires exact dataset/training/spec/plan/code hashes")
        if type(self.training_count) is not int or self.training_count < 1:
            raise ValueError("Checkpoint requires nonempty training cohort")
        if self.transform_state is not None and not isinstance(self.transform_state, StandardizationState):
            raise ValueError("Unsupported checkpoint transform state")

    def fingerprint(self) -> str:
        return fingerprint(self)

    def restore(self, model_ref: ComponentRef, task: TaskPlan, definition: TaskDefinition,
                origin: datetime, codec: CheckpointCodec) -> object:
        if not same_ref(self.model, model_ref):
            raise ValueError("Checkpoint model ID/version/config mismatch")
        if canonical_json(self.task) != canonical_json(task) or self.definition != definition:
            raise ValueError("Checkpoint task/horizon/calendar mismatch")
        if self.fit_cutoff > utc(origin):
            raise ValueError("Checkpoint fit cutoff follows inference origin")
        check_codec(codec, model_ref)
        if (self.codec_id, self.codec_version) != (codec.id, codec.version):
            raise ValueError("Checkpoint codec identity mismatch")
        return codec.decode(self.state, self.definition, self.fit_cutoff)


def check_codec(codec: CheckpointCodec, model_ref: ComponentRef) -> None:
    if codec is None or (codec.model_id, codec.model_version) != (model_ref.id, model_ref.version):
        raise ValueError("No trusted safe checkpoint codec for this model version")


def fit_checkpoint(bound: BoundForecastData, contexts: Iterable[InferenceContext], labels: Iterable[SettledLabel],
                   model: TrainableModel, model_ref: ComponentRef, codec: CheckpointCodec,
                   *, spec_sha256: str, plan_sha256: str, code_sha256: str) -> Checkpoint:
    """Fit only the purged training context. Held evidence never reaches model."""
    if bound.policy.split is None:
        raise ValueError("Training requires explicit split policy")
    if not all(is_digest(value) for value in (spec_sha256, plan_sha256, code_sha256)):
        raise ValueError("Training requires explicit spec/plan/code SHA-256")
    check_model(model, model_ref)
    check_codec(codec, model_ref)  # Fail before fit if no safe persistence path.
    if not isinstance(model, TrainableModel):
        raise ValueError("Expected trainable model")
    contexts, labels = tuple(contexts), tuple(labels)
    expected = {(asset, item.origin.decision_at, item.target_end) for item in bound.origins for asset in bound.data.assets}
    observed = [(asset, context.origin_at, end) for context in contexts for asset, end in context.target_ends.items()]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Training feature cohort differs from bound origins")
    if any(not isinstance(label, SettledLabel) or (label.asset, label.origin_at, label.target_end) not in expected
           for label in labels):
        raise ValueError("Training labels lie outside bound origins")
    transform = Standardize(bound.policy.standardize_fields) if bound.policy.standardize_fields else None
    bundle = prepare_splits(bound.policy.split, bound.definition, contexts, labels, transform=transform)
    training = bundle.inputs.training
    state = model.fit(training)
    return Checkpoint(
        model_ref, bound.task, bound.definition, training.cutoff, codec.id, codec.version,
        codec.encode(state, bound.definition, training.cutoff), bound.fingerprint(),
        fingerprint(training), fingerprint(bound.data.features), spec_sha256, plan_sha256, code_sha256, len(training.labels),
        bundle.inputs.transform_state,
    )
