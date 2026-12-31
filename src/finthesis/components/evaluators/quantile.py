"""Frozen-grid log-return quantile evaluator shared with independent scoring."""
from dataclasses import dataclass
from math import fsum
from statistics import fmean
from typing import ClassVar

from ...core.contracts import ComponentManifest,EvaluationContext,MetricResult
from .reference import EvaluatorMetadata,MetricDefinition,_manifest,_number


def quantile_grid(levels,bounds):
    levels=tuple(_number(q,"quantile level") for q in levels)
    bounds=tuple(_number(q,"coverage bound") for q in bounds)
    if (not levels or any(not 0<q<1 for q in levels)
            or any(a>=b for a,b in zip(levels,levels[1:]))):
        raise ValueError("Quantile grid must be unique, sorted and inside (0,1)")
    if len(bounds)!=2 or bounds[0]>=bounds[1] or not set(bounds)<=set(levels):
        raise ValueError("Coverage bounds require two ordered frozen quantile levels")
    return levels,bounds


def _pinball(actual,predicted,q):
    error=_number(actual-predicted,"quantile residual")
    return _number((q if error>=0 else 1-q)*abs(error),"pinball")


def quantile_losses(actual,quantiles,levels,bounds):
    """Per-row pinball, approximate CRPS, coverage indicator and interval width."""
    actual=_number(actual,"label")
    quantiles={_number(q,"quantile level"):_number(v,"quantile prediction")
               for q,v in dict(quantiles).items()}
    if tuple(sorted(quantiles))!=levels:
        raise ValueError("Prediction quantile grid differs from frozen policy")
    if any(quantiles[a]>quantiles[b] for a,b in zip(levels,levels[1:])):
        raise ValueError("Crossing quantile predictions")
    losses=[_pinball(actual,quantiles[q],q) for q in levels]
    # Approximate CRPS: constant endpoint quantiles on omitted tails;
    # trapezoidal integration of twice the pinball loss on grid [0,1].
    extended=(0.,*levels,1.)
    endpoints=(_pinball(actual,quantiles[levels[0]],0.),*losses,
               _pinball(actual,quantiles[levels[-1]],1.))
    crps=_number(fsum((b-a)*(left+right) for a,b,left,right in
                      zip(extended,extended[1:],endpoints,endpoints[1:])),"approximate CRPS")
    lo,hi=bounds
    result={f"pinball_{q}":loss for q,loss in zip(levels,losses)}
    result.update(mean_pinball=fmean(losses),approx_crps=crps,
                  coverage_error=float(quantiles[lo]<=actual<=quantiles[hi]),
                  interval_width=_number(quantiles[hi]-quantiles[lo],"interval width"))
    return result


def coverage_error(indicators,bounds):
    return _number(abs(fmean(indicators)-(bounds[1]-bounds[0])),"coverage error")


@dataclass(frozen=True)
class QuantileScores:
    """Stable aggregate metric names; independent engine also reports per-level pinball."""
    quantile_levels: tuple[float,...]
    coverage_bounds: tuple[float,float]
    manifest: ClassVar[ComponentManifest]=_manifest("quantile-scores","Frozen-grid quantile log-return metrics")

    def __post_init__(self):
        levels,bounds=quantile_grid(self.quantile_levels,self.coverage_bounds)
        object.__setattr__(self,"quantile_levels",levels)
        object.__setattr__(self,"coverage_bounds",bounds)

    @property
    def metadata(self):
        return EvaluatorMetadata(self.manifest,(
            MetricDefinition("mean_pinball","log return","lower",1),
            MetricDefinition("approx_crps","log return","lower",1),
            MetricDefinition("coverage_error","fraction","lower",1),
        ),(("quantile_levels",self.quantile_levels),("coverage_bounds",self.coverage_bounds)))

    def evaluate(self,context:EvaluationContext)->MetricResult:
        if context.equity:
            raise ValueError("Quantile evaluator does not accept portfolio evidence")
        predictions={}
        labels={}
        for row in context.predictions.rows:
            key=(row.asset,row.origin_at,row.target_end)
            if key in predictions or row.value is not None:
                raise ValueError("Duplicate or scalar prediction in quantile cohort")
            predictions[key]=row.quantiles
        for row in context.labels:
            key=(row.asset,row.origin_at,row.target_end)
            if key in labels:
                raise ValueError("Duplicate settled quantile label")
            labels[key]=row.value
        if not predictions or predictions.keys()!=labels.keys():
            raise ValueError("Expected nonempty exactly matched quantile cohort")
        losses=tuple(quantile_losses(labels[key],predictions[key],self.quantile_levels,self.coverage_bounds)
                     for key in sorted(predictions))
        return MetricResult({
            "mean_pinball":_number(fmean(row["mean_pinball"] for row in losses),"mean pinball"),
            "approx_crps":_number(fmean(row["approx_crps"] for row in losses),"approximate CRPS"),
            "coverage_error":coverage_error([row["coverage_error"] for row in losses],self.coverage_bounds),
        })
