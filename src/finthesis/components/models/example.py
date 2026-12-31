"""Illustrative trainable model adapter stub; not registered or executable."""

from ...core.contracts import (
    ComponentManifest, InferenceContext, PredictionBatch, TrainingContext,
)

MANIFEST = ComponentManifest(
    id="example/model", family="model", version="0.1.0",
    description="Trainable model interface example (stub)", license="MIT",
)


class ExampleModel:
    def fit(self, context: TrainingContext) -> object:
        raise NotImplementedError("Supply a concrete model fit implementation")

    def predict(self, state: object, context: InferenceContext) -> PredictionBatch:
        raise NotImplementedError("Supply a concrete model prediction implementation")
