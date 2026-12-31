"""Independent scoring and paired origin-cluster uncertainty from saved evidence.

Models and training are not involved. The label artifact must represent the
exact authorized evaluation cutoff. Failed/skipped/pending predictions remain
in the expected roster and never receive imputed scores. Quantile CRPS here
is explicitly approximate: trapezoidal integration of pinball over a frozen
grid with constant endpoint quantiles on the omitted tails.
"""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from math import fsum,isfinite,log,sqrt
from random import Random
from statistics import fmean
from types import MappingProxyType
from typing import Mapping

from ...core.contracts import EvaluationContext,Evaluator,Prediction,PredictionBatch,SettledLabel
from ..artifacts.records import (
    ArtifactRef,CohortRecord,LabelEvidence,MetricEvidence,MetricRecord,PredictionEvidence,
    TaskIdentity,canonical,digest,number,plain,utc,
)
from ..artifacts.store import ArtifactStore


@dataclass(frozen=True)
class EvaluationPolicy:
    as_of: datetime
    quantile_levels: tuple[float,...]=()
    coverage_bounds: tuple[float,float] | None=None
    direction_threshold: float=.5
    log_loss_epsilon: float=1e-15
    block_length: int=1
    bootstrap_resamples: int=1000
    bootstrap_seed: int=42
    confidence: float=.95
    minimum_origins: int=20

    def __post_init__(self):
        object.__setattr__(self,"as_of",utc(self.as_of))
        levels=tuple(number(q,"quantile level") for q in self.quantile_levels)
        if any(not 0<q<1 for q in levels) or any(a>=b for a,b in zip(levels,levels[1:])):
            raise ValueError("Quantile grid must be unique, sorted, and inside (0,1)")
        object.__setattr__(self,"quantile_levels",levels)
        if self.coverage_bounds is not None:
            bounds=tuple(number(q,"coverage bound") for q in self.coverage_bounds)
            if len(bounds)!=2 or bounds[0]>=bounds[1] or not set(bounds)<=set(levels):
                raise ValueError("Coverage bounds require two ordered frozen quantile levels")
            object.__setattr__(self,"coverage_bounds",bounds)
        for name in ("direction_threshold","log_loss_epsilon","confidence"):
            object.__setattr__(self,name,number(getattr(self,name),name))
        if not 0<self.direction_threshold<1 or not 0<self.log_loss_epsilon<.5 or 1-self.log_loss_epsilon==1:
            raise ValueError("Invalid direction threshold or representable clipping epsilon")
        if not 0<self.confidence<1:
            raise ValueError("Invalid bootstrap confidence")
        for name in ("block_length","bootstrap_resamples","minimum_origins"):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError("Positive integer bootstrap configuration required")
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed<0:
            raise ValueError("Explicit nonnegative bootstrap seed required")

    def fingerprint(self)->str:
        return sha256(canonical(self)).hexdigest()

    def check_task(self,task:TaskIdentity)->None:
        if self.block_length<task.horizon:
            raise ValueError("Bootstrap block length must be at least forecast horizon")
        if task.output_kind=="quantile":
            if not self.quantile_levels or self.coverage_bounds is None:
                raise ValueError("Quantile metrics require frozen levels and coverage bounds")
        elif self.quantile_levels or self.coverage_bounds is not None:
            raise ValueError("Quantile policy cannot apply to scalar task")


@dataclass(frozen=True)
class ResourceEvidence:
    """Actual saved executor usage, not claim of per-request latency."""
    run_id: str
    attempt: int
    runtime_seconds: float
    charged_cents: int
    failed_attempts: int
    cancelled_attempts: int
    prediction_stage_seconds: float | None
    status: str
    failure_code: str | None


@dataclass(frozen=True)
class EvaluationReport:
    metric_ref: ArtifactRef
    policy_sha256: str
    expected_count: int
    scored_count: int
    status_counts: tuple[tuple[str,int],...]
    empirical_coverage: float | None
    nominal_coverage: float | None
    mean_interval_width: float | None
    resources: ResourceEvidence | None
    warnings: tuple[str,...]


@dataclass(frozen=True)
class PairedCohort:
    asset: str
    origin_at: datetime
    target_end: datetime
    baseline_status: str
    candidate_status: str
    matched: bool

    def __post_init__(self):
        if not isinstance(self.asset,str) or not self.asset.strip():
            raise ValueError("Expected cohort asset")
        object.__setattr__(self,"origin_at",utc(self.origin_at))
        object.__setattr__(self,"target_end",utc(self.target_end))
        allowed=("ok","failed","skipped","pending")
        if (self.origin_at>=self.target_end or self.baseline_status not in allowed
                or self.candidate_status not in allowed or type(self.matched) is not bool
                or self.matched!=(self.baseline_status==self.candidate_status=="ok")):
            raise ValueError("Invalid paired cohort identity/status")


@dataclass(frozen=True)
class PairedMetric:
    name: str
    unit: str
    direction: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    improvement: float | None
    ci_low: float | None
    ci_high: float | None
    sample_count: int
    origin_count: int
    uncertainty_reason: str | None

    def __post_init__(self):
        if (not isinstance(self.name,str) or not self.name.strip() or not isinstance(self.unit,str)
                or not self.unit.strip() or self.direction not in ("higher","lower")
                or type(self.sample_count) is not int or type(self.origin_count) is not int
                or not 0<=self.origin_count<=self.sample_count):
            raise ValueError("Invalid paired metric metadata")
        for name in ("baseline","candidate","delta","improvement","ci_low","ci_high"):
            value=getattr(self,name)
            if value is not None:
                object.__setattr__(self,name,number(value,name))
        defined=(self.baseline,self.candidate,self.delta,self.improvement)
        if self.sample_count==0:
            if any(value is not None for value in defined):
                raise ValueError("Empty matched cohort cannot have metric values")
        elif (any(value is None for value in defined)
                or self.delta!=number(self.candidate-self.baseline,"paired delta")
                or self.improvement!=(self.delta if self.direction=="higher" else -self.delta)):
            raise ValueError("Paired metric values/direction disagree")
        if (self.ci_low is None)!=(self.ci_high is None):
            raise ValueError("Incomplete paired uncertainty interval")
        if self.ci_low is not None:
            if self.sample_count==0 or self.ci_low>self.ci_high or self.uncertainty_reason is not None:
                raise ValueError("Invalid paired uncertainty interval")
        elif not isinstance(self.uncertainty_reason,str) or not self.uncertainty_reason.strip():
            raise ValueError("Undefined uncertainty must have a reason")


@dataclass(frozen=True)
class PairedReport:
    policy_sha256: str
    baseline_metrics: ArtifactRef
    candidate_metrics: ArtifactRef
    label_ref: ArtifactRef
    expected_count: int
    matched_count: int
    matched_cohort_sha256: str
    origin_count: int
    cohort: tuple[PairedCohort,...]
    metrics: tuple[PairedMetric,...]
    warnings: tuple[str,...]

    def __post_init__(self):
        if (not digest(self.policy_sha256) or not digest(self.matched_cohort_sha256)
                or self.baseline_metrics.kind!="metrics" or self.candidate_metrics.kind!="metrics"
                or self.label_ref.kind!="settled_labels"):
            raise ValueError("Invalid paired evidence references")
        cohort=tuple(self.cohort)
        if (any(not isinstance(row,PairedCohort) for row in cohort)
                or len({_key(row) for row in cohort})!=len(cohort)):
            raise ValueError("Duplicate or invalid paired cohort")
        cohort=tuple(sorted(cohort,key=lambda row:(row.origin_at,row.asset,row.target_end)))
        matched=tuple(_key(row) for row in cohort if row.matched)
        if (any(type(value) is not int for value in (self.expected_count,self.matched_count,self.origin_count))
                or self.expected_count!=len(cohort) or self.matched_count!=len(matched)
                or self.origin_count!=len({key[1] for key in matched})
                or self.matched_cohort_sha256!=sha256(canonical(matched)).hexdigest()):
            raise ValueError("Paired cohort counts or digest disagree")
        metrics=tuple(self.metrics)
        if (any(not isinstance(metric,PairedMetric) or metric.sample_count!=len(matched)
                or metric.origin_count!=self.origin_count for metric in metrics)
                or len({metric.name for metric in metrics})!=len(metrics)):
            raise ValueError("Paired metric counts/schema disagree")
        object.__setattr__(self,"cohort",cohort)
        object.__setattr__(self,"metrics",metrics)
        object.__setattr__(self,"warnings",tuple(self.warnings))

    def to_dict(self): return plain(self)

    @classmethod
    def from_dict(cls,payload:Mapping[str,object]):
        fields=dict(payload)
        for name in ("baseline_metrics","candidate_metrics","label_ref"):
            fields[name]=ArtifactRef(**fields[name])
        fields["cohort"]=tuple(PairedCohort(**item) for item in fields["cohort"])
        fields["metrics"]=tuple(PairedMetric(**item) for item in fields["metrics"])
        return cls(**fields)


@dataclass(frozen=True)
class _Definition:
    name:str
    unit:str
    direction:str
    reducer:str="mean"


def _definitions(task:TaskIdentity,policy:EvaluationPolicy)->tuple[_Definition,...]:
    if task.output_kind=="point":
        unit="log return" if task.id=="finthesis/log-return" else "target units"
        result=[_Definition("mae",unit,"lower"),_Definition("rmse",unit,"lower","rms")]
        if task.id=="finthesis/log-return":
            result += [_Definition("mae_bps","log-return bps","lower"),
                       _Definition("rmse_bps","log-return bps","lower","rms")]
        return tuple(result)
    if task.output_kind=="probability":
        return (_Definition("brier","squared probability error","lower"),
                _Definition("log_loss","nats","lower"),_Definition("direction_accuracy","fraction","higher"))
    unit="log return" if task.id=="finthesis/log-return" else "target units"
    return (*(_Definition(f"pinball_{q}",unit,"lower") for q in policy.quantile_levels),
            _Definition("mean_pinball",unit,"lower"),
            _Definition("approx_crps",unit,"lower"),
            _Definition("coverage_error","fraction","lower","coverage_error"))


def _key(row): return row.asset,row.origin_at,row.target_end


def _pinball(actual,predicted,q):
    error=number(actual-predicted,"quantile residual")
    return number((q if error>=0 else 1-q)*abs(error),"pinball")


def _loss(task:TaskIdentity,pred,label,policy:EvaluationPolicy)->dict[str,float]:
    actual=label.value
    if task.output_kind=="point":
        error=number(abs(pred.value-actual),"absolute error")
        result={"mae":error,"rmse":error}
        if task.id=="finthesis/log-return":
            result.update(mae_bps=number(error*10000,"MAE bps"),
                          rmse_bps=number(error*10000,"RMSE bps"))
        return result
    if task.output_kind=="probability":
        p=pred.value
        clipped=min(1-policy.log_loss_epsilon,max(policy.log_loss_epsilon,p))
        return {"brier":(p-actual)**2,"log_loss":-(actual*log(clipped)+(1-actual)*log(1-clipped)),
                "direction_accuracy":float((p>=policy.direction_threshold)==(actual==1))}
    quantiles=dict(pred.quantiles)
    if tuple(quantiles)!=policy.quantile_levels:
        raise ValueError("Prediction quantile grid differs from frozen policy")
    losses=[_pinball(actual,quantiles[q],q) for q in policy.quantile_levels]
    # Extend the lowest/highest quantile value constantly to q=0/1. The
    # approximation is exact only for the resulting quadrature approximation.
    levels=(0.,*policy.quantile_levels,1.)
    endpoints=(_pinball(actual,quantiles[policy.quantile_levels[0]],0.),*losses,
               _pinball(actual,quantiles[policy.quantile_levels[-1]],1.))
    crps=number(fsum((b-a)*(left+right) for a,b,left,right in
                     zip(levels,levels[1:],endpoints,endpoints[1:])),"approximate CRPS")
    lo,hi=policy.coverage_bounds
    result={f"pinball_{q}":loss for q,loss in zip(policy.quantile_levels,losses)}
    result.update(mean_pinball=fmean(losses),approx_crps=crps,
                  coverage_error=float(quantiles[lo]<=actual<=quantiles[hi]),
                  interval_width=number(quantiles[hi]-quantiles[lo],"interval width"))
    return result


def _reduce(definition:_Definition,rows,policy:EvaluationPolicy)->float:
    values=[row[definition.name] for row in rows]
    if not values:
        raise ValueError("No scored cohort")
    if definition.reducer=="rms":
        scale=max(values)
        value=scale*sqrt(fmean((v/scale)**2 for v in values)) if scale else 0.
    elif definition.reducer=="coverage_error":
        low,high=policy.coverage_bounds
        value=abs(fmean(values)-(high-low))
    else:
        value=fmean(values)
    return number(value,"aggregate metric")


def _load(store,prediction_ref,label_ref,policy):
    if prediction_ref.kind!="predictions" or label_ref.kind!="settled_labels":
        raise ValueError("Independent evaluation requires prediction and label artifacts")
    pred=store.read_record(prediction_ref)
    labels=store.read_record(label_ref)
    if not isinstance(pred,PredictionEvidence) or not isinstance(labels,LabelEvidence) or pred.task!=labels.task:
        raise ValueError("Forecast task/version/horizon/calendar/parameters mismatch")
    if labels.as_of!=policy.as_of:
        raise ValueError("Label artifact cutoff must exactly equal evaluation policy cutoff")
    if any(row.origin_at>policy.as_of for row in pred.records):
        raise ValueError("Prediction origin exceeds evaluation cutoff")
    policy.check_task(pred.task)
    return pred,labels


def _score(pred,labels,policy):
    actual={_key(row):row for row in labels.records if row.settled_at<=policy.as_of}
    scored={}
    cohort=[]
    for row in pred.records:
        key=_key(row)
        if row.status!="ok":
            cohort.append(CohortRecord(*key,row.status,row.reason))
        elif key not in actual:
            cohort.append(CohortRecord(*key,"pending","Target label unavailable at exact evaluation cutoff"))
        else:
            scored[key]=_loss(pred.task,row,actual[key],policy)
            cohort.append(CohortRecord(*key))
    return tuple(cohort),scored


def read_run_resources(store:ArtifactStore,run_id:str,attempt:int|None=None,
                       prediction_ref:ArtifactRef|None=None)->ResourceEvidence:
    """Read terminal run evidence, including failures without predictions."""
    manifest=store.read_manifest(run_id,attempt)
    stage_seconds=None
    if prediction_ref is not None:
        outputs=[item for item in manifest.outputs if item.attempt==manifest.attempt and item.artifact==prediction_ref]
        if len(outputs)!=1:
            raise ValueError("Specified run attempt does not uniquely own prediction artifact")
        stage=next(item for item in manifest.record.latest_attempt.stages if item.stage_id==outputs[0].stage_id)
        stage_seconds=stage.elapsed_seconds
    failure=manifest.record.latest_attempt.failure
    return ResourceEvidence(run_id,manifest.attempt,manifest.record.total_elapsed_seconds,
        manifest.record.total_charged_cents,sum(a.status=="failed" for a in manifest.record.attempts),
        sum(a.status=="cancelled" for a in manifest.record.attempts),stage_seconds,
        manifest.status,failure.code if failure else None)


def _check_reference(reference,pred,labels,scored,definitions,policy):
    if reference is None or not scored:
        return
    parameters=dict(getattr(getattr(reference,"metadata",None),"parameters",()))
    if pred.task.output_kind=="probability" and (
            ("threshold" in parameters and parameters["threshold"]!=policy.direction_threshold)
            or ("epsilon" in parameters and parameters["epsilon"]!=policy.log_loss_epsilon)):
        raise ValueError("Reference evaluator configuration differs from frozen policy")
    predictions={_key(row):row for row in pred.records}
    actual={_key(row):row for row in labels.records}
    context=EvaluationContext(policy.as_of,PredictionBatch(tuple(
        Prediction(row.asset,row.origin_at,row.target_end,row.value,dict(row.quantiles))
        for key in scored for row in (predictions[key],))),
        tuple(SettledLabel(row.asset,row.origin_at,row.target_end,row.settled_at,row.value)
              for key in scored for row in (actual[key],)))
    expected={definition.name:_reduce(definition,tuple(scored.values()),policy) for definition in definitions}
    from math import isclose
    observed=reference.evaluate(context).values
    if not observed or any(name not in expected or not isclose(number(value,"reference metric"),expected[name],
                    rel_tol=1e-10,abs_tol=1e-12) for name,value in observed.items()):
        raise ValueError("Reference evaluator disagrees with frozen scoring policy")


def evaluate_forecast(store:ArtifactStore,prediction_ref:ArtifactRef,label_ref:ArtifactRef,
                      policy:EvaluationPolicy,*,reference_evaluator:Evaluator|None=None,
                      source_run_id:str|None=None,source_attempt:int|None=None)->EvaluationReport:
    """Persist independent metrics; evidence is never supplied to a model."""
    pred,labels=_load(store,prediction_ref,label_ref,policy)
    cohort,scored=_score(pred,labels,policy)
    definitions=_definitions(pred.task,policy)
    _check_reference(reference_evaluator,pred,labels,scored,definitions,policy)
    metrics=tuple(MetricRecord(d.name,_reduce(d,tuple(scored.values()),policy) if scored else None,
                               d.unit,d.direction,len(scored),None if scored else "No settled successful predictions")
                  for d in definitions)
    evidence=MetricEvidence("forecast",cohort,metrics,(prediction_ref,label_ref),pred.task.calendar,
                            pred.task,None,policy.fingerprint(),plain(policy))
    ref=store.put("metrics",evidence)
    counts=tuple((status,sum(row.status==status for row in cohort)) for status in ("ok","failed","skipped","pending"))
    actual_coverage=nominal=width=None
    warnings=[]
    if len(scored)!=len(cohort):
        warnings.append("Some expected predictions were not scored; no outcomes were imputed.")
    if pred.task.output_kind=="quantile":
        nominal=policy.coverage_bounds[1]-policy.coverage_bounds[0]
        actual_coverage=fmean(row["coverage_error"] for row in scored.values()) if scored else None
        width=fmean(row["interval_width"] for row in scored.values()) if scored else None
        warnings.append("Approximate CRPS uses frozen-grid trapezoidal pinball integration and constant endpoint tails.")
    resources=read_run_resources(store,source_run_id,source_attempt,prediction_ref) if source_run_id is not None else None
    if resources is None:
        warnings.append("Source run resource usage not supplied; unknown, not zero.")
    return EvaluationReport(ref,policy.fingerprint(),len(cohort),len(scored),counts,actual_coverage,nominal,
                            width,resources,tuple(warnings))


def _metric_sources(store,ref,policy):
    if ref.kind!="metrics":
        raise ValueError("Paired evaluation requires saved metric evidence")
    evidence=store.read_record(ref)
    if (not isinstance(evidence,MetricEvidence) or evidence.evidence_kind!="forecast"
            or evidence.policy_sha256!=policy.fingerprint()):
        raise ValueError("Saved metric policy differs from frozen paired-evaluation policy")
    sources={source.kind:source for source in evidence.sources}
    pred,labels=_load(store,sources["predictions"],sources["settled_labels"],policy)
    cohort,scored=_score(pred,labels,policy)
    if cohort!=evidence.cohort:
        raise ValueError("Saved metric cohort differs from independent scoring roster")
    # Verify saved metrics use the exact frozen reducer, not substituted values.
    definitions=_definitions(pred.task,policy)
    expected={d.name:(_reduce(d,tuple(scored.values()),policy) if scored else None,
                     d.unit,d.direction,len(scored)) for d in definitions}
    actual={r.name:(r.value,r.unit,r.direction,r.sample_count) for r in evidence.metrics}
    if actual!=expected:
        raise ValueError("Saved metric values differ from frozen scoring policy")
    return pred,labels,sources,cohort,scored


def _quantile(values,probability):
    values=sorted(values)
    index=probability*(len(values)-1)
    floor=int(index)
    fraction=index-floor
    lower,upper=values[floor],values[min(floor+1,len(values)-1)]
    if lower==upper:
        return number(lower,"bootstrap percentile")
    # Weighted interpolation avoids overflow from upper-lower when signs
    # differ. Clamp roundoff to the sorted endpoints.
    value=lower*(1-fraction)+upper*fraction
    return number(min(upper,max(lower,value)),"bootstrap percentile")


def paired_evaluation(store:ArtifactStore,baseline_metrics:ArtifactRef,candidate_metrics:ArtifactRef,
                      policy:EvaluationPolicy)->PairedReport:
    """Compute paired deltas and deterministic moving-block bootstrap CIs.

    All assets at an origin travel together in each resampled block. Only the
    explicitly matched scored intersection is evaluated, and the entire
    expected roster and both statuses are retained. No claim of significance.
    """
    left,labels_left,source_left,cohort_left,loss_left=_metric_sources(store,baseline_metrics,policy)
    right,labels_right,source_right,cohort_right,loss_right=_metric_sources(store,candidate_metrics,policy)
    if left.task!=right.task or source_left["settled_labels"]!=source_right["settled_labels"]:
        raise ValueError("Paired evaluation requires identical tasks and immutable label evidence")
    status_left={_key(r):r.status for r in cohort_left}
    status_right={_key(r):r.status for r in cohort_right}
    if status_left.keys()!=status_right.keys():
        raise ValueError("Expected forecast rosters differ; no silently intersected evaluation")
    keys=tuple(sorted(status_left,key=lambda key:(key[1],key[0],key[2])))
    matched=tuple(key for key in keys if key in loss_left and key in loss_right)
    cohort=tuple(PairedCohort(*key,status_left[key],status_right[key],key in loss_left and key in loss_right)
                 for key in keys)
    grouped={}
    for key in matched:
        grouped.setdefault(key[1],[]).append(key)
    origins=tuple(sorted(grouped))
    n=len(origins)
    enough=n>=max(policy.minimum_origins,2*policy.block_length)
    definitions=_definitions(left.task,policy)
    # Resample one block cohort at a time, retaining only scalar replicates.
    # This bounds memory by the origin roster plus metrics × resamples.
    replicates={definition.name:[] for definition in definitions}
    if enough:
        rng=Random(policy.bootstrap_seed)
        for _ in range(policy.bootstrap_resamples):
            indices=[]
            while len(indices)<n:
                start=rng.randrange(n-policy.block_length+1)
                indices.extend(range(start,start+policy.block_length))
            sample=tuple(key for index in indices[:n] for key in grouped[origins[index]])
            for definition in definitions:
                replicates[definition.name].append(number(
                    _reduce(definition,[loss_right[k] for k in sample],policy)
                    -_reduce(definition,[loss_left[k] for k in sample],policy),"bootstrap delta"))
    metrics=[]
    for definition in definitions:
        base=candidate=delta=improvement=low=high=None
        reason=None
        if matched:
            base=_reduce(definition,[loss_left[key] for key in matched],policy)
            candidate=_reduce(definition,[loss_right[key] for key in matched],policy)
            delta=number(candidate-base,"paired delta")
            improvement=delta if definition.direction=="higher" else -delta
            if enough:
                alpha=(1-policy.confidence)/2
                low,high=_quantile(replicates[definition.name],alpha),_quantile(replicates[definition.name],1-alpha)
            else:
                reason="Insufficient distinct origin clusters for frozen moving-block bootstrap"
        else:
            reason="No matched successful settled prediction pairs"
        metrics.append(PairedMetric(definition.name,definition.unit,definition.direction,base,candidate,
                                    delta,improvement,low,high,len(matched),n,reason))
    warnings=["Paired intervals are percentile moving-block bootstrap estimates, not significance guarantees."]
    if len(matched)!=len(keys):
        warnings.append("Paired results cover only the explicit matched scored cohort; not all expected forecasts.")
        warnings.append("Bootstrap blocks use adjacent matched origins; omitted origins can compress temporal gaps.")
    return PairedReport(policy.fingerprint(),baseline_metrics,candidate_metrics,source_left["settled_labels"],
                        len(keys),len(matched),sha256(canonical(matched)).hexdigest(),n,cohort,tuple(metrics),tuple(warnings))


def _saved_policy(evidence:MetricEvidence)->EvaluationPolicy:
    if not isinstance(evidence,MetricEvidence) or evidence.policy is None:
        raise ValueError("Expected saved frozen evaluation policy")
    policy=EvaluationPolicy(**plain(evidence.policy))
    if policy.fingerprint()!=evidence.policy_sha256:
        raise ValueError("Saved policy is not a recognized canonical evaluation policy")
    return policy


def persist_evaluation_report(store:ArtifactStore,report:EvaluationReport)->ArtifactRef:
    """Store read-only evaluation diagnostics using the generic report artifact."""
    evidence=store.read_record(report.metric_ref)
    if not isinstance(evidence,MetricEvidence) or evidence.policy_sha256!=report.policy_sha256:
        raise ValueError("Evaluation report policy differs from saved evidence")
    policy=_saved_policy(evidence)
    _,_,sources,_,_=_metric_sources(store,report.metric_ref,policy)
    expected=evaluate_forecast(store,sources["predictions"],sources["settled_labels"],policy,
                               source_run_id=report.resources.run_id if report.resources else None,
                               source_attempt=report.resources.attempt if report.resources else None)
    if report!=expected:
        raise ValueError("Evaluation report differs from verified scoring and run evidence")
    return store.put("comparison",{"report_kind":"independent_evaluation","report":plain(report)})


def _verify_paired_sources(store:ArtifactStore,report:PairedReport):
    left=store.read_record(report.baseline_metrics)
    right=store.read_record(report.candidate_metrics)
    if (not isinstance(left,MetricEvidence) or not isinstance(right,MetricEvidence)
            or left.policy_sha256!=report.policy_sha256 or right.policy_sha256!=report.policy_sha256
            or report.label_ref not in left.sources or report.label_ref not in right.sources
            or left.task!=right.task):
        raise ValueError("Paired report source policy/task/label identities disagree")
    status_left={_key(row):row.status for row in left.cohort}
    status_right={_key(row):row.status for row in right.cohort}
    if (status_left.keys()!=status_right.keys() or status_left.keys()!={_key(row) for row in report.cohort}
            or any(row.baseline_status!=status_left[_key(row)] or row.candidate_status!=status_right[_key(row)]
                   for row in report.cohort)):
        raise ValueError("Paired report cohort differs from saved metric inputs")
    expected={row.name:(row.unit,row.direction) for row in left.metrics}
    if (expected!={row.name:(row.unit,row.direction) for row in right.metrics}
            or expected!={row.name:(row.unit,row.direction) for row in report.metrics}):
        raise ValueError("Paired report metric definitions differ from saved evidence")
    # Equal scored rosters must reproduce the saved single-arm metrics exactly.
    # Subset-specific deltas have no such shortcut; their numerical evidence
    # was verified on persistence, not recomputed by this read-only API.
    for evidence,arm in ((left,"baseline"),(right,"candidate")):
        if sum(row.status=="ok" for row in evidence.cohort)==report.matched_count:
            values={row.name:row.value for row in evidence.metrics}
            if any(getattr(row,arm)!=values[row.name] for row in report.metrics):
                raise ValueError("Paired values disagree with full matched single-arm metrics")


def persist_paired_report(store:ArtifactStore,report:PairedReport)->ArtifactRef:
    """Content-addressed comparison evidence; no models or data refresh."""
    _verify_paired_sources(store,report)
    policy=_saved_policy(store.read_record(report.baseline_metrics))
    expected=paired_evaluation(store,report.baseline_metrics,report.candidate_metrics,policy)
    if report!=expected:
        raise ValueError("Paired report differs from verified scoring and bootstrap evidence")
    return store.put("comparison",report.to_dict())


def read_paired_report(store:ArtifactStore,ref:ArtifactRef)->PairedReport:
    """Load verified saved uncertainty without recomputing it."""
    if ref.kind!="comparison":
        raise ValueError("Expected saved comparison artifact")
    report=PairedReport.from_dict(store.read(ref))
    _verify_paired_sources(store,report)
    return report


def evaluation_runtime_sha256(implementation_sha256:str,policy:EvaluationPolicy)->str:
    """Bind trusted implementation and frozen handler config into reuse key."""
    if not digest(implementation_sha256):
        raise ValueError("Explicit trusted implementation SHA-256 required")
    return sha256(canonical({"implementation_sha256":implementation_sha256,
                             "evaluation_policy_sha256":policy.fingerprint()})).hexdigest()


class ForecastEvaluationHandler:
    """Trusted evaluate-stage adapter with policy-bound runtime identity.

    Standalone evaluation supports reference-free independent scoring. The
    explicit workflow adapter additionally checks the evaluator selected by
    the validated plan; changing handler policy must change runtime identity.
    """

    def __init__(self,store:ArtifactStore,policy:EvaluationPolicy,implementation_sha256:str,
                 reference_evaluator:Evaluator):
        self.store=store
        self.policy=policy
        self.runtime_sha256=evaluation_runtime_sha256(implementation_sha256,policy)
        self.reference=reference_evaluator

    def __call__(self,stage,inputs,context):
        from ...core.research_spec import BenchmarkPlan,HypothesisPlan,EvaluatePlan
        if (stage.kind!="evaluate" or set(inputs)!={"predictions","labels"}
                or context.code_sha256!=self.runtime_sha256):
            raise ValueError("Expected forecast evaluate stage and policy-bound runtime identity")
        spec=context.plan.spec
        if isinstance(spec.plan,(BenchmarkPlan,HypothesisPlan)):
            group=spec.plan.benchmark if isinstance(spec.plan,HypothesisPlan) else spec.plan
            spec=group.experiments[int(stage.scope.removeprefix("arm-"))]
        plan=spec.plan
        if not isinstance(plan,EvaluatePlan) or plan.evidence_kind!="forecast" or spec.as_of!=self.policy.as_of:
            raise ValueError("Evaluation policy cutoff differs from leaf spec")
        manifest=getattr(self.reference,"manifest",None)
        if len(plan.evaluators)!=1 or manifest is None:
            raise ValueError("Explicit trusted reference evaluator required")
        declared=plan.evaluators[0]
        if (manifest.family,manifest.id,manifest.version)!=(declared.kind,declared.id,declared.version):
            raise ValueError("Trusted evaluator identity differs from plan")
        for name,value in declared.parameters.items():
            if not hasattr(self.reference,name) or canonical(getattr(self.reference,name))!=canonical(value):
                raise ValueError("Trusted evaluator parameters differ from plan")
        predictions=self.store.resolve("predictions",inputs["predictions"].digest)
        labels=self.store.resolve("settled_labels",inputs["labels"].digest)
        context.check()
        report=evaluate_forecast(self.store,predictions,labels,self.policy,reference_evaluator=self.reference)
        return {"result":self.store.artifact_value(report.metric_ref)}
