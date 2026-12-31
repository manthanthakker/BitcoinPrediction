"""Illustrative evaluator adapter stub; not registered or executable."""

from ...core.contracts import ComponentManifest, EvaluationContext, MetricResult

MANIFEST = ComponentManifest(
    id="example/evaluator", family="evaluator", version="0.1.0",
    description="Evaluator interface example (stub)", license="MIT",
)


class ExampleEvaluator:
    def evaluate(self, context: EvaluationContext) -> MetricResult:
        raise NotImplementedError("Supply a concrete evidence evaluator")
