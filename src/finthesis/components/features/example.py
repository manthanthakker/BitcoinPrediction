"""Illustrative feature adapter stub; not registered or executable."""

from ...core.contracts import ComponentManifest, FeatureBatch, ObservationContext

MANIFEST = ComponentManifest(
    id="example/feature", family="feature", version="0.1.0",
    description="Feature interface example (stub)", license="MIT",
)


class ExampleFeature:
    def transform(self, context: ObservationContext) -> FeatureBatch:
        raise NotImplementedError("Supply a concrete feature transformation")
