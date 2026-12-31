"""Illustrative strategy adapter stub; not registered or executable."""

from ...core.contracts import ComponentManifest, DecisionContext, Signal

MANIFEST = ComponentManifest(
    id="example/strategy", family="strategy", version="0.1.0",
    description="Strategy interface example (stub)", license="MIT",
)


class ExampleStrategy:
    def signal(self, context: DecisionContext) -> tuple[Signal, ...]:
        raise NotImplementedError("Supply a concrete signal-generation rule")
