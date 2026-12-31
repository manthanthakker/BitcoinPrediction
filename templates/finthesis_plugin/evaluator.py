"""Evaluator scaffold: reuse exact settled cohort, declare metric semantics."""
from finthesis.components.evaluators.reference import ReturnErrors,EvaluatorMetadata,MetricDefinition
from finthesis.core.contracts import ComponentManifest,EvaluationContext,MetricResult
from finthesis.core.registry import Compatibility,ComponentDescriptor

MANIFEST=ComponentManifest("template/mae-bps","evaluator","0.1.0","MAE expressed in basis points","MIT",
                           ("offline","settled-evidence"))


class MAEBasisPoints:
    manifest=MANIFEST
    metadata=EvaluatorMetadata(MANIFEST,(MetricDefinition("mae_bps","basis points","lower",1),))
    def evaluate(self,context: EvaluationContext)->MetricResult:
        # The existing evaluator checks exact keys, finite values and no
        # implicit dropped labels; this custom metric simply converts units.
        value=ReturnErrors().evaluate(context).values["mae"]*10_000
        from math import isfinite
        if not isfinite(value):
            raise ValueError("Nonfinite basis-point error")
        return MetricResult({"mae_bps":value})


DESCRIPTOR=ComponentDescriptor(MANIFEST,"templates.finthesis_plugin.evaluator:MAEBasisPoints",
    compatibility=Compatibility(task_outputs=("point",),supported_tasks=("finthesis/log-return",),
                                evidence_kinds=("forecast",),metrics=(("mae_bps","lower"),)))
