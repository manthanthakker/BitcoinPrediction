"""Adapter around the sklearn forest estimator used by the legacy BTC model.

Shares its deterministic CPU settings (50 trees, minimum leaf size 3, seed 42
and one worker), but takes explicit feature vectors and settled task labels
instead of invoking the legacy price dataset/target pipeline. This is a fixed
baseline, not the legacy hyperparameter search. No estimator is loaded or
imported until fit; fitted state is in-memory and serialization is not exposed.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

from ...core.contracts import (
    ComponentManifest, FeatureBatch, InferenceContext, Observation,
    PredictionBatch, TaskDefinition, TrainingContext,
)
from .baselines import (
    ModelMetadata, finite_number, prediction, training_labels,
    validate_inference, validate_state,
)


def _index(batch: FeatureBatch) -> dict[str, tuple[Observation, ...]]:
    groups: dict[str, list[Observation]] = {}
    seen = set()
    for row in batch.rows:
        key = row.asset, row.observed_at
        if not row.asset or key in seen:
            raise ValueError("Empty asset or duplicate feature observation")
        seen.add(key)
        groups.setdefault(row.asset, []).append(row)
    return {asset: tuple(sorted(rows, key=lambda row: row.observed_at))
            for asset, rows in groups.items()}


def _vector(
    groups: dict[str, tuple[Observation, ...]], asset: str,
    origin: datetime, fields: tuple[str, ...],
) -> list[float]:
    # Never join training features by the fit cutoff: they must have been
    # available at the label's original decision timestamp.
    available = (row for row in reversed(groups.get(asset, ()))
                 if row.available_at <= origin)
    row = next(available, None)
    if row is None:
        raise ValueError(f"No feature observation available for {asset} at {origin.isoformat()}")
    values = []
    for field in fields:
        if field not in row.values:
            raise ValueError(f"Missing required feature {field!r} for {asset}")
        values.append(finite_number(row.values[field], f"feature {field!r}"))
    return values


@dataclass(frozen=True)
class ForestState:
    task: TaskDefinition
    cutoff: datetime
    feature_fields: tuple[str, ...]
    seed: int
    estimator: object


@dataclass(frozen=True)
class RandomForest:
    feature_fields: tuple[str, ...]
    seed: int = 42
    manifest: ClassVar[ComponentManifest] = ComponentManifest(
        id="finthesis/random-forest", family="model", version="0.1.0",
        description="Fixed seeded sklearn forest on explicit feature vectors",
        license="MIT", capabilities=("point", "probability", "trainable"),
        dependencies=("scikit-learn==1.6.1",),
    )

    def __post_init__(self) -> None:
        fields = tuple(self.feature_fields)
        if not fields or any(not isinstance(field, str) or not field for field in fields):
            raise ValueError("Expected nonempty feature field names")
        if len(fields) != len(set(fields)):
            raise ValueError("Duplicate feature field name")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        object.__setattr__(self, "feature_fields", fields)

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(self.manifest, self.feature_fields)

    def fit(self, context: TrainingContext) -> ForestState:
        labels = training_labels(context)
        groups = _index(context.features)
        matrix = [_vector(groups, label.asset, label.origin_at, self.feature_fields)
                  for label in labels]
        y = [float(label.value) for label in labels]
        try:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        except ImportError as error:
            raise RuntimeError("RandomForest requires scikit-learn==1.6.1") from error
        estimator_type = (RandomForestRegressor if context.task.output_kind == "point"
                          else RandomForestClassifier)
        estimator = estimator_type(n_estimators=50, min_samples_leaf=3,
                                   random_state=self.seed, n_jobs=1)
        estimator.fit(matrix, y)
        return ForestState(context.task, context.cutoff, self.feature_fields, self.seed, estimator)

    def predict(self, state: ForestState, context: InferenceContext) -> PredictionBatch:
        validate_inference(context)
        if not isinstance(state, ForestState):
            raise ValueError("RandomForest requires fitted ForestState")
        validate_state(state.task, state.cutoff, context)
        if state.feature_fields != self.feature_fields or state.seed != self.seed:
            raise ValueError("Forest state configuration does not match model")
        assets = sorted(context.target_ends)
        groups = _index(context.features)
        matrix = [_vector(groups, asset, context.origin_at, self.feature_fields) for asset in assets]
        if context.task.output_kind == "point":
            values = state.estimator.predict(matrix)
        else:
            classes = list(state.estimator.classes_)
            probabilities = state.estimator.predict_proba(matrix)
            # A one-class training sample still has a well-defined P(up).
            values = probabilities[:, classes.index(1.0)] if 1.0 in classes else [0.0] * len(assets)
        if len(values) != len(assets):
            raise ValueError("Estimator prediction count does not match requested assets")
        return PredictionBatch(tuple(prediction(context, asset, value)
                                     for asset, value in zip(assets, values)))
