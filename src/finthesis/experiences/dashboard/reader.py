"""Read-only catalog, runtime, artifact and redacted trace diagnostics."""
from __future__ import annotations

from collections import Counter
from importlib.metadata import PackageNotFoundError,version
from pathlib import Path
import json
import re

from ...core.catalog import builtin_registry, catalog_health, CatalogCheck
from ...engine.artifacts.records import (
    ArtifactRef, EquityEvidence, MetricEvidence, PredictionEvidence, LabelEvidence, digest, plain,
)
from ...engine.artifacts.store import ArtifactStore
from ...engine.evaluation.comparison import RunSelection,compare_runs,render_svg
from ...engine.evaluation.hypothesis import read_hypothesis_result
from ...engine.runtime.executor import LocalRunStore
from ...engine.runtime.planner import StageKind
from ...core.research_spec import ResearchSpec,BenchmarkPlan,HypothesisPlan

_MAX_RUNS=100
_MAX_POINTS=200
_MAX_TRACE=100
_FAILURES={"cancelled","timeout","budget_exceeded","execution_error"}
_STATUSES={"queued","running","succeeded","failed","cancelled","pending","skipped","ok"}
_TOOLS={"tools/list","catalog","describe","schema","approved_plans","validate","plan","submit","status","cancel",
        "artifacts","get_artifact","compare","report"}


def _safe_document(path,max_bytes):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a trusted local diagnostic file")
    with path.open("rb") as stream:
        data=stream.read(max_bytes+1)
    if len(data)>max_bytes:
        raise ValueError("Diagnostic file exceeds size limit")
    def unique(items):
        out={}
        for key,value in items:
            if key in out:raise ValueError("Duplicate diagnostic key")
            out[key]=value
        return out
    return json.loads(data,object_pairs_hook=unique,parse_constant=lambda _:(_ for _ in ()).throw(ValueError("Invalid number")))


def _stage(stage_id):
    scope,sep,kind=stage_id.rpartition(".")
    if sep and (scope=="root" or re.fullmatch(r"arm-[0-9]{3,}",scope)) and kind in StageKind.__args__:
        return stage_id
    return "<redacted-stage>"


def _failure(failure):
    if failure is None:return None
    return failure.code if failure.code in _FAILURES else "execution_error"


def _installed(name):
    try:return version(name)
    except PackageNotFoundError:return None


def _catalog_checks(path):
    if path is None:return ()
    data=_safe_document(path,512*1024)
    if not isinstance(data,list):
        raise ValueError("Expected catalog check array")
    # Supports the exact CatalogCheck schema or catalog_health() output;
    # free-form evidence is never copied into the dashboard.
    result=[]
    for row in data:
        if not isinstance(row,dict):raise ValueError("Invalid catalog check")
        if "conformance" in row:
            state=row["conformance"]
            if state.get("status")=="untested":continue
            result.append(CatalogCheck(row["id"],row["version"],state["status"],state["evidence"]))
        else:
            result.append(CatalogCheck(**row))
    return tuple(result)


def _trace(path,known_ids):
    if path is None:
        return {"status":"not_supplied","entries":[]}
    try:
        data=_safe_document(path,512*1024)
        if not isinstance(data,dict) or data.get("schema_version")!=1 or not isinstance(data.get("entries"),list):
            raise ValueError
        rows=[]
        for index,item in enumerate(data["entries"][:_MAX_TRACE],1):
            if (not isinstance(item,dict) or type(item.get("sequence")) is not int
                    or item["sequence"]!=index or item.get("tool") not in _TOOLS or type(item.get("ok")) is not bool):
                raise ValueError
            # Only typed IDs/status and digests leave the trace. No raw user
            # question, tool arguments/results, free-text errors or paths.
            row={"sequence":index,"tool":item["tool"],"ok":item["ok"]}
            for key in ("request_sha256","result_sha256"):
                if not digest(item.get(key)):raise ValueError
                row[key]=item[key]
            run_id=item.get("run_id")
            if isinstance(run_id,str) and run_id in known_ids:row["run_id"]=run_id
            if item.get("status") in _STATUSES:row["status"]=item["status"]
            artifacts=item.get("artifact_ids",[])
            if isinstance(artifacts,list):
                row["artifact_ids"]=[value for value in artifacts[:50] if digest(value)]
            rows.append(row)
        return {"status":"operator_supplied_unverified_tool_trace","entries":rows,
                "total":len(data["entries"]),"truncated":len(data["entries"])>_MAX_TRACE}
    except (ValueError,TypeError,KeyError,OSError,OverflowError):
        return {"status":"invalid_or_unreadable_trace","entries":[]}


def _metric(metric):
    # Metric names/units are reviewed evaluator metadata; no arbitrary reason
    # strings, policy parameters or dataset locators are displayed.
    return {"evidence_kind":metric.evidence_kind,"currency":metric.currency,"calendar":metric.calendar,
            "policy_sha256":metric.policy_sha256,"cohort_status":dict(Counter(r.status for r in metric.cohort)),
            "values":[{"name":m.name,"value":m.value,"unit":m.unit,"direction":m.direction,
                       "sample_count":m.sample_count,"defined":m.value is not None} for m in metric.metrics]}


def _points(series):
    # Bound local HTML. Keep explicit sample count and indicate truncation;
    # do not interpolate or silently imply full-resolution evidence.
    return {"points":series[:_MAX_POINTS],"total":len(series),"truncated":len(series)>_MAX_POINTS}


def _equity(evidence,include_rows):
    result={"kind":"equity","asset":evidence.asset,"currency":evidence.currency,"rows":len(evidence.records)}
    if include_rows:
        points=[]
        peak=None
        for row in evidence.records:
            peak=row.equity if peak is None else max(peak,row.equity)
            points.append({"at":row.at.isoformat(),"equity":row.equity,"exposure":row.exposure,
                           "drawdown":1-row.equity/peak,"costs":row.costs})
        result.update(_points(points))
    return result


def _predictions(evidence,labels,include_rows):
    result={"kind":"predictions","model_id":evidence.model_id,"model_version":evidence.model_version,
            "task":evidence.task.id,"calendar":evidence.task.calendar,
            "cohort_status":dict(Counter(row.status for row in evidence.records)),
            "has_matched_labels":labels is not None}
    if include_rows:
        actual={ (r.asset,r.origin_at,r.target_end):r.value for r in labels.records} if labels is not None else {}
        points=[]
        for row in evidence.records:
            value=row.value
            if value is None and row.quantiles:
                value=dict(row.quantiles).get(.5)
            points.append({"asset":row.asset,"origin":row.origin_at.isoformat(),"target":row.target_end.isoformat(),
                           "status":row.status,"prediction":value if row.status=="ok" else None,
                           "actual":actual.get((row.asset,row.origin_at,row.target_end)) if row.status=="ok" else None,
                           "quantiles":list(row.quantiles.items()) if hasattr(row.quantiles,"items") else plain(row.quantiles)})
        result.update(_points(points))
    return result


class DashboardReader:
    """Existing local workspace only; no job submission, writes, downloads or plugin imports."""
    def __init__(self,workspace,*,registry=None,catalog_checks=None,trace_path=None):
        root=Path(workspace)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Expected an existing local workspace")
        self.artifacts=ArtifactStore(root/"artifacts",read_only=True)
        self.runtime=LocalRunStore(root/"runtime",read_only=True)
        self.registry=builtin_registry() if registry is None else registry
        self.checks=_catalog_checks(catalog_checks)
        self.trace_path=trace_path

    def _ids(self):
        ids=set()
        for folder in (self.artifacts.runs,self.runtime.root):
            for path in folder.iterdir():
                if digest(path.name):
                    ids.add(path.name)
        return tuple(sorted(ids))

    def _run(self,run_id):
        summary={"run_id":run_id,"status":"unknown","evidence_status":"unavailable"}
        record=None
        try:
            record=self.runtime.read(run_id)
            if record:
                attempt=record.latest_attempt
                summary.update(status=record.status,attempt=attempt.number,plan_sha256=record.plan_sha256,
                               code_sha256=record.code_sha256,elapsed_seconds=record.total_elapsed_seconds,
                               charged_cents=record.total_charged_cents,failure_code=_failure(attempt.failure),
                               updated_at=attempt.transitions[-1].at,
                               stages=[{"id":_stage(row.stage_id),"status":row.status,
                                        "elapsed_seconds":row.elapsed_seconds,"failure":_failure(row.failure)} for row in attempt.stages])
        except (OSError,ValueError,TypeError,KeyError):
            summary["status"]="invalid_runtime_record"
        manifest=None
        if summary.get("status") in ("queued","running"):
            summary["evidence_status"]="incomplete_running"
        else:
            try:
                manifest=self.artifacts.read_manifest(run_id,summary.get("attempt"))
                if record is not None and record!=manifest.record:
                    raise ValueError("Conflicting runtime and terminal evidence")
                if summary["status"] not in ("unknown",manifest.status):
                    raise ValueError("Conflicting runtime and terminal status")
                summary.update(status=manifest.status,attempt=manifest.attempt,evidence_status="verified_terminal",
                               spec_sha256=manifest.spec_sha256,plan_sha256=manifest.record.plan_sha256,
                               code_sha256=manifest.record.code_sha256,elapsed_seconds=manifest.record.total_elapsed_seconds,
                               charged_cents=manifest.record.total_charged_cents)
                if "stages" not in summary:
                    attempt=manifest.record.latest_attempt
                    summary.update(updated_at=attempt.transitions[-1].at,failure_code=_failure(attempt.failure),
                                   stages=[{"id":_stage(row.stage_id),"status":row.status,
                                            "elapsed_seconds":row.elapsed_seconds,"failure":_failure(row.failure)} for row in attempt.stages])
            except (OSError,ValueError,TypeError,KeyError):
                manifest=None
                summary["evidence_status"]="missing_or_invalid_terminal_manifest"
        return summary,manifest

    def _details(self,manifest,include_rows):
        if manifest is None:return {"status":"no_verified_terminal_evidence","artifacts":[]}
        spec=ResearchSpec.from_dict(json.loads(manifest.plan_json)["spec"])
        details={"status":"verified_terminal","workflow":spec.kind,"calendar":spec.calendar,
                 "as_of":spec.as_of.isoformat(),"artifacts":[],"metrics":[],"series":[],"comparison":None,"hypothesis":None}
        for saved in manifest.outputs:
            if saved.attempt!=manifest.attempt:continue
            ref=saved.artifact
            details["artifacts"].append({"stage":_stage(saved.stage_id),"kind":ref.kind,
                                         "digest":ref.digest,"size_bytes":ref.size_bytes})
            if ref.kind not in ("metrics","predictions","equity_ledger","hypothesis_report"):
                continue
            try:
                evidence=self.artifacts.read_record(ref)
                if isinstance(evidence,MetricEvidence):
                    details["metrics"].append({"stage":_stage(saved.stage_id),**_metric(evidence)})
                    if evidence.evidence_kind=="forecast":
                        sources={source.kind:self.artifacts.read_record(source) for source in evidence.sources}
                        details["series"].append({"stage":_stage(saved.stage_id),**_predictions(sources["predictions"],sources["settled_labels"],include_rows)})
                    elif not any(item.artifact.kind=="equity_ledger" and item.attempt==manifest.attempt
                                 and item.stage_id.rpartition(".")[0]==saved.stage_id.rpartition(".")[0]
                                 for item in manifest.outputs):
                        equity=self.artifacts.read_record(evidence.sources[0])
                        details["series"].append({"stage":_stage(saved.stage_id),**_equity(equity,include_rows)})
                elif isinstance(evidence,EquityEvidence):
                    details["series"].append({"stage":_stage(saved.stage_id),**_equity(evidence,include_rows)})
                elif isinstance(evidence,PredictionEvidence):
                    details["series"].append({"stage":_stage(saved.stage_id),**_predictions(evidence,None,include_rows)})
                elif ref.kind=="hypothesis_report":
                    details["hypothesis"]={"status":"pending_preregistered_finalization"}
            except (ValueError,KeyError,TypeError,OSError):
                details["artifacts"][-1]["status"]="invalid_payload"
        if isinstance(spec.plan,(BenchmarkPlan,HypothesisPlan)):
            group=spec.plan.benchmark if isinstance(spec.plan,HypothesisPlan) else spec.plan
            try:
                selections=[RunSelection(manifest.run_id,manifest.attempt,f"arm-{i:03d}",f"Arm {i+1}")
                            for i in range(len(group.experiments))]
                baseline=next(i for i,child in enumerate(group.experiments) if child.fingerprint()==group.baseline)
                details["comparison"]=self._comparison(selections[baseline],tuple(v for i,v in enumerate(selections) if i!=baseline),include_rows)
            except (ValueError,KeyError,TypeError,OSError,StopIteration):
                details["comparison"]={"status":"missing_or_incompatible_saved_comparison"}
        return details

    def _comparison(self,baseline,candidates,include_rows):
        report=compare_runs(self.artifacts,baseline,candidates)
        result={"status":"verified_saved_comparison","baseline":report.baseline,
                "deltas":[{"arm":row.arm,"metric":row.metric,"unit":row.unit,"delta":row.delta,
                           "improvement":row.improvement,"uncertainty":None} for row in report.deltas]}
        if include_rows:
            try:result["svg"]=render_svg(report)
            except ValueError:result["chart_status"]="select_single_asset_required"
        return result

    def _selected_comparison(self,path,include_rows):
        try:
            raw=_safe_document(path,16*1024)
            if not isinstance(raw,dict) or set(raw)!={"baseline","candidates"} or not isinstance(raw["candidates"],list) or not 1<=len(raw["candidates"])<=5:
                raise ValueError
            def selection(value):
                if not isinstance(value,dict) or set(value)-{"run_id","attempt","scope"}:
                    raise ValueError
                return RunSelection(**value)
            return self._comparison(selection(raw["baseline"]),tuple(selection(v) for v in raw["candidates"]),include_rows)
        except (ValueError,KeyError,TypeError,OSError):
            return {"status":"missing_or_incompatible_saved_comparison"}

    def _hypothesis(self,ref_digest,run_id):
        if ref_digest is None:return None
        if not digest(ref_digest):raise ValueError("Invalid hypothesis artifact digest")
        try:
            ref=self.artifacts.resolve("hypothesis_report",ref_digest)
            result=read_hypothesis_result(self.artifacts,ref)
            if run_id and not any(arm.run_id==run_id for arm in result.arms):
                raise ValueError
            return {"status":"verified_hypothesis_decision","digest":ref.digest,"outcome":result.outcome,
                    "protocol_sha256":result.protocol_sha256,"arms":[{"role":a.arm.role,"run_id":a.run_id,
                     "status":a.status,"matched_count":a.matched_count,"value":a.value,"baseline_value":a.baseline_value,
                     "improvement":a.improvement,"interval_low":a.interval_low,"interval_high":a.interval_high} for a in result.arms]}
        except (ValueError,KeyError,TypeError,OSError):
            return {"status":"missing_or_invalid_hypothesis_result"}

    def snapshot(self,*,run_id=None,include_rows=False,hypothesis_digest=None,comparison_path=None):
        if type(include_rows) is not bool or (run_id is not None and not digest(run_id)):
            raise ValueError("Invalid dashboard selection")
        catalog=[{"id":entry["id"],"version":entry["version"],"family":entry["family"],
                  "capabilities":entry["capabilities"],"conformance":entry["conformance"]["status"]}
                 for entry in catalog_health(self.registry,self.checks)]
        ids=self._ids()
        # Bounded, explicit lexicographic run index. Choose a requested run or
        # latest available timestamp within the index; never conceal truncation.
        summaries=[]
        selected_id=run_id
        selected_manifest=None
        for identity in ids[:_MAX_RUNS]:
            row,manifest=self._run(identity)
            summaries.append(row)
            if identity==run_id:selected_manifest=manifest
        summaries.sort(key=lambda row:row.get("updated_at",""),reverse=True)
        if selected_id is None and summaries:
            selected_id=summaries[0]["run_id"]
            _,selected_manifest=self._run(selected_id)
        elif run_id is not None and run_id not in ids[:_MAX_RUNS]:
            row,selected_manifest=self._run(run_id)
            summaries.append(row)
        details=self._details(selected_manifest,include_rows)
        if comparison_path is not None:details["comparison"]=self._selected_comparison(comparison_path,include_rows)
        decision=self._hypothesis(hypothesis_digest,run_id)
        if decision is not None:details["hypothesis"]=decision
        return {"schema_version":1,"read_only":True,"row_disclosure":include_rows,
                "catalog":catalog,"catalog_status_counts":dict(Counter(row["conformance"] for row in catalog)),
                "runs":summaries,"run_count":len(ids),"run_index_truncated":len(ids)>_MAX_RUNS,
                "selected_run_id":selected_id,"selected":details,
                "interfaces":{"sdk":"available_local","cli":"available_local","mcp_optional_version":_installed("mcp"),
                              "mcp_server_status":"not_probed","shared_runtime":True,
                              "trace":_trace(self.trace_path,set(ids))}}
