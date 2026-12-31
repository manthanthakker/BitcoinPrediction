"""Preregister exact execution identities, then report immutable held-out evidence.

The local timestamp and content-addressed records establish a reproducible local
protocol, not external notarization or proof that a human never saw outcomes.
No data, labels or model execution is read during preregistration.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping

from ...core.hypothesis import ArmExecution, ArmRole, CohortKey, HypothesisProtocol
from ...core.research_spec import HypothesisPlan
from ..artifacts.records import ArtifactRef, canonical, plain
from ..artifacts.store import ArtifactStore, _mkdir, _publish, _read_bytes, _json
from ..runtime.planner import ExecutionPlan
from .comparison import RunSelection, _load, _compare_loaded
from .independent import EvaluationPolicy, persist_paired_report, read_paired_report


@dataclass(frozen=True)
class ExecutionBinding:
    """Trusted compiled plan plus input identities, not input payloads."""
    plan: ExecutionPlan
    input_digests: Mapping[str,str]
    code_sha256: str


@dataclass(frozen=True)
class RunLink:
    spec_sha256: str
    attempt: int
    paired_report: ArtifactRef | None = None

    def __post_init__(self):
        if type(self.attempt) is not int or self.attempt!=1:
            raise ValueError("Preregistered evaluation uses the first terminal attempt; retries are diagnostics")
        if self.paired_report is not None and self.paired_report.kind!="comparison":
            raise ValueError("Expected persisted paired comparison")


@dataclass(frozen=True)
class ArmResult:
    arm: ArmRole
    run_id: str
    scope: str
    attempt: int
    run_status: str
    status: str
    metric_ref: ArtifactRef | None
    paired_report: ArtifactRef | None
    status_counts: tuple[tuple[str,int],...]
    value: float | None
    baseline_value: float | None
    improvement: float | None
    interval_low: float | None
    interval_high: float | None
    matched_count: int
    reason: str | None


@dataclass(frozen=True)
class HypothesisResult:
    protocol_ref: ArtifactRef
    protocol_sha256: str
    outcome: str
    reason: str
    arms: tuple[ArmResult,...]
    charged_cents: int
    elapsed_seconds: float
    warnings: tuple[str,...]
    schema_version: int = 1


def freeze_protocol(store: ArtifactStore, binding: ExecutionBinding, roles, cohort, *,
                    evaluation_policy: EvaluationPolicy | None = None,
                    minimum_matched_fraction: float = 1., require_interval: bool = True,
                    separate_bindings: Mapping[str,ExecutionBinding] | None = None) -> ArtifactRef:
    """Freeze exact plan, code, data identities, roles, thresholds and cohort.

    A group can run as one compiled hypothesis or exact separately compiled leaf
    plans supplied before execution. No late changes to planned input hashes
    or seeds, including after a failed attempt. A changed protocol is a new
    investigation, not a replacement for an unfavorable result.
    """
    plan=binding.plan
    if not isinstance(plan,ExecutionPlan) or not isinstance(plan.spec.plan,HypothesisPlan):
        raise ValueError("Expected compiled hypothesis plan")
    if evaluation_policy is not None and evaluation_policy.as_of!=plan.spec.as_of:
        raise ValueError("Evaluation policy cutoff differs from hypothesis")
    children=plan.spec.plan.benchmark.experiments
    from ...core.research_spec import BacktestPlan,EvaluatePlan
    from .policies import portfolio_metric_policy_sha256
    from ..backtest.metrics import valuation_sessions
    cohort=tuple(cohort)
    metric_policy_sha256=evaluation_policy.fingerprint() if evaluation_policy else None
    if all(isinstance(child.plan,BacktestPlan) or
           isinstance(child.plan,EvaluatePlan) and child.plan.evidence_kind=="portfolio" for child in children):
        if evaluation_policy is not None:
            raise ValueError("Forecast evaluation policy cannot be used for portfolio hypothesis")
        policies=dict(plan.backtest_policies)
        hashes={portfolio_metric_policy_sha256(child.plan,policies.get(f"arm-{i:03d}"))
                for i,child in enumerate(children)}
        if len(hashes)!=1:
            raise ValueError("Portfolio hypothesis metric policies differ")
        metric_policy_sha256=next(iter(hashes))
        # The declared backtest roster is knowable before execution; do not
        # allow preregistration to silently drop any scheduled period.
        if all(isinstance(child.plan,BacktestPlan) for child in children):
            policy=policies["arm-000"]
            sessions=valuation_sessions(policy.replay)
            instants=(sessions[0].open_at,*(session.close_at for session in sessions))
            expected={CohortKey(policy.accounting.asset,left,right) for left,right in zip(instants,instants[1:])}
            if set(cohort)!=expected or len(cohort)!=len(expected):
                raise ValueError("Hypothesis cohort differs from complete frozen backtest roster")
    group_id=plan.idempotency_key(binding.input_digests,code_sha256=binding.code_sha256)
    if separate_bindings is not None and set(separate_bindings)!={child.fingerprint() for child in children}:
        raise ValueError("Separate bindings must cover all declared arms")
    executions=[]
    for index,child in enumerate(children):
        key=child.fingerprint()
        if separate_bindings is None:
            executions.append(ArmExecution(key,group_id,plan.fingerprint(),binding.code_sha256,f"arm-{index:03d}"))
        else:
            item=separate_bindings[key]
            if item.plan.spec.fingerprint()!=key or item.code_sha256!=binding.code_sha256:
                raise ValueError("Separate execution differs from declared arm or implementation")
            group_policy=dict(plan.backtest_policies).get(f"arm-{index:03d}")
            if dict(item.plan.backtest_policies).get("root")!=group_policy:
                raise ValueError("Separate arm backtest policy differs from frozen group")
            for input_key,digest in item.input_digests.items():
                group_key=(input_key.replace("dataset:root.","dataset:arm-%03d."%index,1)
                           if input_key.startswith("dataset:root.") else input_key)
                if binding.input_digests.get(group_key)!=digest:
                    raise ValueError("Separate execution input identity differs from frozen group")
            group_plugins={plugin.key:plugin for plugin in plan.plugins}
            if any(group_plugins.get(plugin.key)!=plugin for plugin in item.plan.plugins):
                raise ValueError("Separate execution plugin identities differ from frozen group")
            executions.append(ArmExecution(key,item.plan.idempotency_key(item.input_digests,code_sha256=item.code_sha256),
                                           item.plan.fingerprint(),item.code_sha256,"root"))
    protocol=HypothesisProtocol(plan.spec,plan.fingerprint(),tuple(roles),tuple(executions),tuple(cohort),
                                datetime.now(timezone.utc),
                                metric_policy_sha256,
                                minimum_matched_fraction,require_interval)
    return store.put("hypothesis_report",{"record_kind":"hypothesis_protocol","protocol":protocol.to_dict(),
                                          "protocol_sha256":protocol.fingerprint()})


def read_protocol(store,ref):
    if ref.kind!="hypothesis_report":
        raise ValueError("Expected hypothesis protocol")
    payload=store.read(ref)
    if payload.get("record_kind")!="hypothesis_protocol":
        raise ValueError("Expected preregistered protocol")
    protocol=HypothesisProtocol.from_dict(payload["protocol"])
    if protocol.fingerprint()!=payload["protocol_sha256"]:
        raise ValueError("Protocol fingerprint mismatch")
    return protocol


def _keys(rows):
    return {CohortKey(row.asset,row.origin_at,row.target_end) for row in rows}


def _arm_metric(loaded,manifest,scope):
    stages={stage["id"] for stage in loaded.plan["stages"]
            if stage["scope"]==scope and stage["kind"] in ("evaluate","portfolio-metrics")}
    return next((output.artifact for output in manifest.outputs
                 if output.attempt==manifest.attempt and output.stage_id in stages
                 and output.artifact.kind=="metrics"),None)


def _finalize(store: ArtifactStore, protocol_ref: ArtifactRef, links, *, verify_numeric: bool) -> HypothesisResult:
    """Link first terminal attempts; do not search or rerun any models."""
    protocol=read_protocol(store,protocol_ref)
    plan=protocol.spec.plan
    links=tuple(links)
    if (any(not isinstance(link,RunLink) for link in links)
            or len({link.spec_sha256 for link in links})!=len(links)
            or {link.spec_sha256 for link in links}!={arm.spec_sha256 for arm in protocol.arms}):
        raise ValueError("Link each frozen arm exactly once")
    links={link.spec_sha256:link for link in links}
    cohort=set(protocol.cohort)
    loaded={}
    manifests={}
    refs={}
    warnings=["Local preregistration is not independent notarization or proof of unseen outcomes.",
              "Only the declared primary candidate determines the outcome. Ablations and placebos are descriptive."]
    for execution in protocol.executions:
        link=links[execution.spec_sha256]
        selection=RunSelection(execution.run_id,link.attempt,execution.scope,execution.spec_sha256)
        manifest=manifests.get(selection.run_id)
        item=_load(store,selection,manifest=manifest)
        manifest=item.manifest
        if (item.spec.fingerprint()!=execution.spec_sha256
                or manifest.record.plan_sha256!=execution.plan_sha256
                or manifest.record.code_sha256!=execution.code_sha256):
            raise ValueError("Linked manifest differs from preregistered execution")
        if datetime.fromisoformat(manifest.record.attempts[0].transitions[0].at)<protocol.frozen_at:
            raise ValueError("Execution started before preregistration")
        previous=manifests.get(manifest.run_id)
        if previous is not None and previous.attempt!=manifest.attempt:
            raise ValueError("A group run must link the same immutable attempt across arms")
        manifests[manifest.run_id]=manifest
        loaded[execution.spec_sha256]=item
        refs[execution.spec_sha256]=_arm_metric(item,manifest,execution.scope)
        if item.metric:
            if _keys(item.metric.cohort)!=cohort:
                raise ValueError("Saved cohort differs from frozen expected roster")
            if protocol.evaluation_policy_sha256!=item.metric.policy_sha256:
                raise ValueError("Saved metric policy differs from frozen policy")
    baseline=loaded[plan.benchmark.baseline]
    results=[]
    for arm in protocol.arms:
        key=arm.spec_sha256
        item=loaded[key]
        link=links[key]
        metric_ref=refs[key]
        metric=item.metric
        counts={}
        if metric:
            for row in metric.cohort:
                counts[row.status]=counts.get(row.status,0)+1
        else:
            counts["failed" if item.manifest.status=="failed" else
                   "skipped" if item.manifest.status=="cancelled" else "pending"]=len(cohort)
        selected=[entry for entry in metric.metrics if entry.name==plan.metric] if metric else []
        if selected and (len(selected)!=1 or selected[0].direction!=plan.direction):
            raise ValueError("Primary metric direction or identity mismatches preregistration")
        value=selected[0].value if selected else None
        base_value=effect=low=high=None
        matched=counts.get("ok",0) if arm.role=="baseline" else 0
        reason=None
        if arm.role=="baseline":
            if link.paired_report is not None:
                raise ValueError("Baseline cannot have a paired report")
        elif metric and baseline.metric:
            # Reuse the saved comparison's exact task/label/evaluator and
            # policy compatibility checks even if scored sets differ.
            report=_compare_loaded((baseline,item))
            warnings.extend(report.warnings)
            if link.paired_report is not None:
                paired=read_paired_report(store,link.paired_report)
                if (paired.baseline_metrics!=refs[plan.benchmark.baseline]
                        or paired.candidate_metrics!=metric_ref
                        or paired.policy_sha256!=protocol.evaluation_policy_sha256
                        or _keys(paired.cohort)!=cohort):
                    raise ValueError("Paired evidence differs from frozen arms or cohort")
                if verify_numeric and persist_paired_report(store,paired)!=link.paired_report:
                    raise ValueError("Paired report is not the verified canonical evidence")
                primary=next((entry for entry in paired.metrics if entry.name==plan.metric),None)
                if primary is not None:
                    if primary.direction!=plan.direction:
                        raise ValueError("Paired metric direction differs")
                    value,base_value,effect=primary.candidate,primary.baseline,primary.improvement
                    low,high=primary.ci_low,primary.ci_high
                    if low is not None and plan.direction=="lower":
                        low,high=-high,-low
                    matched=paired.matched_count
                    reason=primary.uncertainty_reason
                warnings.extend(paired.warnings)
            elif metric.evidence_kind=="forecast":
                raise ValueError("Persisted independent paired evidence required for all completed forecast arms")
            else:
                delta=next((entry for entry in report.deltas if entry.metric==plan.metric),None)
                if delta is not None and delta.improvement is not None:
                    value,base_value,effect=delta.candidate_value,delta.baseline_value,delta.improvement
                    matched=delta.candidate_samples
                reason="No saved paired interval for portfolio outcomes"
        else:
            if link.paired_report is not None:
                raise ValueError("Cannot pair an arm without terminal metric evidence")
            reason="Missing baseline or arm metric evidence"
        status="succeeded" if metric is not None else item.manifest.status
        if item.manifest.status!="succeeded":
            warnings.append(f"{arm.label}: overall linked run ended {item.manifest.status}.")
        results.append(ArmResult(arm,item.manifest.run_id,item.selection.scope,item.manifest.attempt,
                                 item.manifest.status,status,metric_ref,link.paired_report,
                                 tuple(sorted(counts.items())),value,base_value,effect,low,high,matched,reason))
    primary=next(item for item in results if item.arm.role=="candidate")
    base=next(item for item in results if item.arm.role=="baseline")
    cost=sum(manifest.record.total_charged_cents for manifest in manifests.values())
    seconds=sum(manifest.record.total_elapsed_seconds for manifest in manifests.values())
    budget=protocol.spec.budget
    threshold=plan.minimum_improvement
    if cost>budget.max_cost_cents or seconds>budget.max_seconds:
        outcome,reason="inconclusive","Group resource budget exceeded"
    elif base.metric_ref is None or primary.metric_ref is None:
        outcome,reason="failed","Baseline or primary candidate has no terminal metric evidence"
    elif primary.matched_count/len(cohort)<protocol.minimum_matched_fraction or primary.improvement is None:
        outcome,reason="inconclusive","Insufficient matched evidence or undefined primary metric"
    elif protocol.require_interval:
        if primary.interval_low is None or primary.interval_high is None:
            outcome,reason="inconclusive","Required paired uncertainty unavailable"
        elif primary.improvement>0 and primary.improvement>=threshold and primary.interval_low>0 and primary.interval_low>=threshold:
            outcome,reason="supported","Point estimate and paired interval meet preregistered improvement threshold"
        elif primary.interval_high<=0 or primary.interval_high<threshold:
            outcome,reason="not_supported","Paired interval fails preregistered improvement threshold"
        else:
            outcome,reason="inconclusive","Paired interval overlaps preregistered decision threshold"
    elif primary.improvement>0 and primary.improvement>=threshold:
        outcome,reason="descriptively_supported","Matched point estimate meets threshold; no statistical claim"
    else:
        outcome,reason="not_supported","Matched point estimate fails threshold; no statistical claim"
    if any(result.arm.role=="placebo" and result.improvement is not None
           and result.improvement>0 and result.improvement>=threshold for result in results):
        warnings.append("A placebo also meets the point-effect threshold; interpretation requires caution.")
    return HypothesisResult(protocol_ref,protocol.fingerprint(),outcome,reason,tuple(results),
                            cost,seconds,tuple(dict.fromkeys(warnings)))


def finalize_hypothesis(store: ArtifactStore, protocol_ref: ArtifactRef, links) -> HypothesisResult:
    """Verify paired scores/intervals against immutable evidence before deciding.

    Numerical verification only, no training, data refresh or prediction.
    """
    return _finalize(store,protocol_ref,links,verify_numeric=True)


def _decision_path(store,protocol_ref,*,create=False):
    folder=store.root/"hypothesis-decisions"
    if create:
        store._writable()
        _mkdir(folder)
    elif folder.is_symlink() or not folder.is_dir():
        raise ValueError("Missing or unsafe hypothesis decision directory")
    return folder/f"{protocol_ref.digest}.json"


def persist_hypothesis_result(store,protocol_ref,links):
    """Publish one immutable decision per protocol; identical retries idempotent."""
    result=finalize_hypothesis(store,protocol_ref,links)
    ref=store.put("hypothesis_report",{"record_kind":"hypothesis_result","result":plain(result)})
    _publish(_decision_path(store,protocol_ref,create=True),canonical({"protocol":plain(protocol_ref),"result":plain(ref)}))
    return ref


def read_hypothesis_result(store,ref):
    """Verify a saved result card against the frozen protocol and saved evidence only."""
    if ref.kind!="hypothesis_report":
        raise ValueError("Expected hypothesis result artifact")
    payload=store.read(ref)
    if payload.get("record_kind")!="hypothesis_result":
        raise ValueError("Expected hypothesis result card")
    saved=payload["result"]
    protocol_ref=ArtifactRef(**saved["protocol_ref"])
    decision=_json(_read_bytes(_decision_path(store,protocol_ref)))
    if decision!={"protocol":plain(protocol_ref),"result":plain(ref)}:
        raise ValueError("Result card is not the immutable protocol decision")
    links=tuple(RunLink(arm["arm"]["spec_sha256"],arm["attempt"],
                        ArtifactRef(**arm["paired_report"]) if arm["paired_report"] is not None else None)
                for arm in saved["arms"])
    result=_finalize(store,protocol_ref,links,verify_numeric=False)
    if plain(result)!=saved:
        raise ValueError("Result card differs from verified saved evidence")
    return result
