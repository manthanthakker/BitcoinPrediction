"""Scoped tool facade over the same SDK. No transport dependency or execution code."""
from dataclasses import dataclass
import json
from types import MappingProxyType
from threading import Lock
from typing import Mapping

from ...sdk import ArtifactRef,ResearchClient,ResearchSpec,RunSelection,SDKError,to_jsonable
from ...engine.artifacts.records import digest
from ...engine.artifacts.store import _safe
from ...engine.runtime.planner import ExecutionPlan
from .schema import research_spec_schema

MAX_RESULT_BYTES=128*1024
MAX_INPUT_BYTES=64*1024
SAFE_ARTIFACTS=frozenset(("metrics","comparison","benchmark_collection","hypothesis_report"))
EXPLICIT_RESULT_ARTIFACTS=SAFE_ARTIFACTS|{"predictions","equity_ledger","settled_labels"}
_DEFAULT_SECONDS=120
_HARD_MAX_SECONDS=300


class ScopeError(ValueError):
    pass


@dataclass(frozen=True)
class ApprovedPlan:
    """Only trusted local operator code creates this binding, never tool input."""
    label:str
    plan:ExecutionPlan
    bindings:Mapping[str,ArtifactRef]
    result_kinds:frozenset[str]=SAFE_ARTIFACTS

    def __post_init__(self):
        if not isinstance(self.label,str) or not self.label.strip() or len(self.label)>120:
            raise ValueError("Explicit bounded plan label required")
        if not isinstance(self.plan,ExecutionPlan):
            raise ValueError("Expected compiled plan")
        bindings=dict(self.bindings)
        if set(bindings)!=set(self.plan.required_input_digests()) or any(
                not isinstance(value,ArtifactRef) for value in bindings.values()):
            raise ValueError("Exact trusted immutable plan bindings required")
        for stage in self.plan.stages:
            for binding in stage.inputs:
                if binding.digest_key is not None and bindings[binding.digest_key].digest!=binding.external_ref:
                    raise ValueError("Approved external artifact differs from compiled reference")
        kinds=frozenset(self.result_kinds)
        if not kinds<=EXPLICIT_RESULT_ARTIFACTS:
            raise ValueError("Never expose raw dataset bindings, checkpoint state or arbitrary artifacts")
        object.__setattr__(self,"result_kinds",kinds)
        object.__setattr__(self,"bindings",MappingProxyType(bindings))


def _json_bytes(value):
    return json.dumps(value,allow_nan=False,separators=(",",":"),sort_keys=True).encode()


def _page(items,offset,limit):
    if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=50:
        raise ScopeError("Expected nonnegative offset and page size 1–50")
    end=min(len(items),offset+limit)
    return {"items":list(items[offset:end]),"total":len(items),
            "next_offset":end if end<len(items) else None}


def _bounded(value):
    payload=to_jsonable(value)
    if len(_json_bytes(payload))>MAX_RESULT_BYTES:
        raise ScopeError("Result exceeds local output limit; request a smaller page")
    return payload


def _redact_spec(value):
    """Return proposal metadata only; operator-owned path values never leave the process."""
    if isinstance(value,dict):
        return {key:("<operator-owned>" if key in ("path","cache_dir","checkpoint_path","account_namespace")
                     else _redact_spec(item)) for key,item in value.items() if key!="metadata"}
    if isinstance(value,list):
        return [_redact_spec(item) for item in value]
    return value


def _proposal(value):
    if not isinstance(value,dict) or len(_json_bytes(value))>MAX_INPUT_BYTES:
        raise ScopeError("Expected bounded JSON research specification")
    _safe(value)
    return ResearchSpec.from_dict(value)


class ResearchTools:
    """Explicit local process authorization. No path/credential/shell/install tools.

    All runs are operator-preapproved exact compiled plans plus immutable inputs.
    Caller-provided JSON can be validated but cannot select arbitrary provider
    files, dynamic model code, or new execution bindings. Approval is not a
    boolean supplied by the agent. Each session owns a separate approved roster.
    """
    def __init__(self,client:ResearchClient,approved=(),*,allow_submit=False,allow_cancel=False,
                 max_seconds=_DEFAULT_SECONDS):
        if not isinstance(client,ResearchClient) or client.executor.allow_network:
            raise ValueError("Expected trusted offline SDK")
        if type(allow_submit) is not bool or type(allow_cancel) is not bool:
            raise ValueError("Explicit operator authorization required")
        if type(max_seconds) is not int or not 1<=max_seconds<=_HARD_MAX_SECONDS:
            raise ValueError("Operator execution ceiling must be 1–300 seconds")
        self.client=client
        self.max_seconds=max_seconds
        self.allow_submit,self.allow_cancel=allow_submit,allow_cancel
        self._plans={}
        self._runs={}
        self._submit_lock=Lock()
        for item in approved:
            if not isinstance(item,ApprovedPlan):
                raise ValueError("Only trusted compiled plans may be approved")
            plan=item.plan
            plan.verify_registry(client.registry,policy=client.executor.policy)
            specs=[plan.spec]
            child=getattr(plan.spec.plan,"benchmark",plan.spec.plan)
            specs.extend(getattr(child,"experiments",()))
            if any(spec.budget.allow_network or spec.budget.max_cost_cents
                   or spec.budget.max_workers!=1 or spec.budget.max_seconds>self.max_seconds
                   or getattr(spec.plan,"mode",None)=="live" for spec in specs):
                raise ValueError("Approved plan exceeds offline no-spend local scope")
            for plugin in plan.plugins:
                descriptor=client.registry.lookup(plugin.id,family=plugin.kind,version=plugin.version)
                if descriptor.manifest.network_required or descriptor.resources.gpus:
                    raise ValueError("Approved plan requires prohibited network or GPU")
            # Resolve every explicitly approved binding before granting access;
            # merely guessing an artifact hash never grants the agent access.
            for ref in item.bindings.values():
                client.get_artifact(ref)
            identity=plan.fingerprint()
            run_id=plan.idempotency_key({k:v.digest for k,v in item.bindings.items()},
                                        code_sha256=client.executor.code_sha256)
            if identity in self._plans or run_id in self._runs:
                raise ValueError("Duplicate approved plan identity")
            self._plans[identity]=(item,run_id)
            self._runs[run_id]=identity

    def _approved(self,plan_id):
        if not digest(plan_id) or plan_id not in self._plans:
            raise ScopeError("Unknown or unauthorized approved plan")
        return self._plans[plan_id]

    def _run(self,run_id):
        if not digest(run_id) or run_id not in self._runs:
            raise ScopeError("Unknown or unauthorized run")
        return self._approved(self._runs[run_id])

    def catalog(self,family=None,offset=0,limit=20):
        return _page(self.client.discover(family),offset,limit)

    def describe(self,component_id,family=None,version=None):
        if not isinstance(component_id,str) or len(component_id)>256:
            raise ScopeError("Invalid component identity")
        return self.client.describe(component_id,family=family,version=version)

    def schema(self):
        return {"schema_version":1,"json_schema":research_spec_schema(),"research_spec":{
            "required":["schema_version","kind","as_of","timezone","calendar","seed","budget","plan"],
            "kinds":["backtest","train","infer","evaluate","benchmark","hypothesis"],
            "component_ref":{"kind":"dataset|feature|task|model|strategy|evaluator",
                             "id":"namespaced component ID","version":"exact semantic version",
                             "parameters":"JSON object; see describe parameter schema"},
            "budget":{"max_seconds":f"integer 1–{self.max_seconds} for approved execution","max_workers":1,
                      "max_cost_cents":0,"allow_network":False},
            "timestamps":"timezone-aware ISO 8601; as_of is an explicit cutoff",
            "validation":"SDK validate is authoritative; use approved_plans for operator-bound examples."},
            "capabilities":{"submit":self.allow_submit,"cancel":self.allow_cancel,
                            "network":False,"real_orders":False,"hosted_model":False,
                            "data_binding":"operator-only exact immutable input artifacts"}}

    def approved_plans(self,offset=0,limit=20):
        rows=[{"plan_id":key,"run_id":run_id,"label":item.label,"spec":_redact_spec(item.plan.spec.to_dict())}
              for key,(item,run_id) in sorted(self._plans.items())]
        return _page(rows,offset,limit)

    def validate(self,spec=None,plan_id=None):
        if (spec is None)==(plan_id is None):
            raise ScopeError("Supply one JSON proposal or an authorized plan ID")
        parsed=self._approved(plan_id)[0].plan.spec if plan_id is not None else _proposal(spec)
        result=self.client.validate(parsed)
        return {"valid":result.valid,"issues":[{"code":issue.code,"path":issue.path,"severity":issue.severity}
                                                 for issue in result.issues],
                "requirements":to_jsonable(result.requirements),
                "spec_sha256":result.spec.fingerprint() if result.spec else None}

    def plan(self,plan_id):
        item,run_id=self._approved(plan_id)
        plan=item.plan
        policies={scope:{"policy_sha256":policy.fingerprint(),
                         "accounting":to_jsonable(policy.accounting),
                         "annualization":to_jsonable(policy.annualization),
                         "warmup_start":to_jsonable(policy.replay.warmup_start),
                         "start":to_jsonable(policy.replay.start),"end":to_jsonable(policy.replay.end),
                         "as_of":to_jsonable(policy.replay.as_of),
                         "decision_delay":to_jsonable(policy.replay.decision_delay),
                         "calendar":policy.replay.calendar,"session_count":len(policy.replay.sessions)}
                  for scope,policy in plan.backtest_policies}
        return {"plan_id":plan_id,"run_id":run_id,"spec_sha256":plan.spec.fingerprint(),
                "backtest_policies":policies,"stages":[{"id":stage.id,"kind":stage.kind,"scope":stage.scope,
                           "dependencies":list(stage.dependencies)} for stage in plan.stages],
                "required_input_keys":list(plan.required_input_digests()),"mode":"approved-offline-plan"}

    def submit(self,plan_id):
        if not self.allow_submit:
            raise ScopeError("Operator has not enabled execution")
        item,run_id=self._approved(plan_id)
        if not self._submit_lock.acquire(blocking=False):
            raise ScopeError("Another approved execution is active")
        try:
            result=self.client.submit(item.plan,item.bindings)
        finally:
            self._submit_lock.release()
        if result.record.run_id!=run_id:
            raise ScopeError("SDK returned an unexpected execution identity")
        return {"run_id":run_id,"status":result.record.status,
                "attempt":result.record.latest_attempt.number,"reused":result.reused}

    def status(self,run_id):
        self._run(run_id)
        record=self.client.status(run_id)
        latest=record.latest_attempt
        return {"run_id":run_id,"status":record.status,"attempt":latest.number,
                "charged_cents":record.total_charged_cents,"elapsed_seconds":record.total_elapsed_seconds,
                "failure_code":latest.failure.code if latest.failure else None,
                "stages":[{"id":s.stage_id,"status":s.status} for s in latest.stages]}

    def cancel(self,run_id,attempt=None):
        if not self.allow_cancel:
            raise ScopeError("Operator has not enabled cancellation")
        self._run(run_id)
        record=self.client.cancel(run_id,attempt=attempt)
        return {"run_id":run_id,"status":record.status,"attempt":record.latest_attempt.number}

    def artifacts(self,run_id,attempt=None,offset=0,limit=20):
        item,_=self._run(run_id)
        manifest=self.client.list_artifacts(run_id,attempt)
        return _page([{"stage":entry.stage_id,"port":entry.port,"artifact":to_jsonable(entry.artifact)}
                      for entry in manifest.outputs if entry.attempt==manifest.attempt
                      and entry.artifact.kind in item.result_kinds],offset,limit)

    def get_artifact(self,run_id,artifact_digest,attempt=None,offset=0,limit=20):
        item,_=self._run(run_id)
        if not digest(artifact_digest):
            raise ScopeError("Invalid artifact digest")
        manifest=self.client.list_artifacts(run_id,attempt)
        refs={entry.artifact for entry in manifest.outputs if entry.attempt==manifest.attempt
              and entry.artifact.digest==artifact_digest and entry.artifact.kind in item.result_kinds}
        if len(refs)!=1:
            raise ScopeError("Artifact not authorized for this run")
        ref=refs.pop()
        payload=to_jsonable(self.client.get_artifact(ref))
        # Metric summaries plus paginated cohort; do not expose raw source
        # snapshots, weights, checkpoint state, or arbitrary artifact paths.
        if isinstance(payload,dict) and any(isinstance(payload.get(key),list) for key in ("cohort","records")):
            payload={**payload,**{key:_page(payload[key],offset,limit) for key in ("cohort","records")
                                 if isinstance(payload.get(key),list)}}
            # Raw accounting payload can be much larger than the bounded
            # projection; only authorized ledger rows may leave this surface.
            payload.pop("accounting_payload",None)
        elif offset!=0:
            raise ScopeError("Artifact is not paginated")
        return {"artifact":to_jsonable(ref),"payload":payload}

    def _selection(self,raw):
        if not isinstance(raw,dict) or set(raw)-{"run_id","attempt","scope"}:
            raise ScopeError("Expected run selection without arbitrary strings or paths")
        self._run(raw.get("run_id"))
        return RunSelection(**raw)

    def _comparison_selections(self,baseline,candidates):
        selections=(self._selection(baseline),*(self._selection(raw) for raw in candidates))
        for selection in selections:
            item,_=self._run(selection.run_id)
            if "metrics" not in item.result_kinds:
                raise ScopeError("Operator has not authorized comparison metrics for this run")
        return selections[0],selections[1:]

    def _row_access(self,selections,evidence_kind):
        required={"predictions","settled_labels"} if evidence_kind=="forecast" else {"equity_ledger"}
        return all(required<=self._run(selection.run_id)[0].result_kinds for selection in selections)

    def compare(self,baseline,candidates,offset=0,limit=20):
        if not isinstance(candidates,list) or not 1<=len(candidates)<=5:
            raise ScopeError("Expected 1–5 comparison candidates")
        left,right=self._comparison_selections(baseline,candidates)
        report=self.client.compare(left,right)
        payload=report.to_dict()
        # Preserve matched status and identities, redact price/forecast/label
        # values unless all operator-approved plans expose row-level evidence.
        if not self._row_access((left,*right),report.evidence_kind):
            payload["cohort"]=[{**row,"actual":None,"cells":[{**cell,"prediction":None,"quantiles":[]}
                               for cell in row["cells"]]} for row in payload["cohort"]]
        payload["cohort"]=_page(payload["cohort"],offset,limit)
        # Plot data may contain hundreds of points; report renders separately.
        payload.pop("plot_series")
        return payload

    def report(self,baseline,candidates,asset=None):
        if not isinstance(candidates,list) or not 1<=len(candidates)<=5:
            raise ScopeError("Expected 1–5 comparison candidates")
        if asset is not None and (not isinstance(asset,str) or len(asset)>32):
            raise ScopeError("Expected bounded asset symbol")
        left,right=self._comparison_selections(baseline,candidates)
        comparison=self.client.compare(left,right)
        if not self._row_access((left,*right),comparison.evidence_kind):
            raise ScopeError("Operator has not approved row-level chart evidence")
        return {"media_type":"image/svg+xml","svg":self.client.report(left,right,asset=asset)}

    def invoke(self,method,**kwargs):
        """Structured stable safe result. Tool errors never echo raw exceptions."""
        allowed={"catalog","describe","schema","approved_plans","validate","plan","submit",
                 "status","cancel","artifacts","get_artifact","compare","report"}
        try:
            if method not in allowed:
                raise ScopeError("Unknown tool")
            return {"ok":True,"value":_bounded(getattr(self,method)(**kwargs))}
        except SDKError as error:
            return {"ok":False,"error":{"code":error.code,"message":str(error)}}
        except ScopeError as error:
            return {"ok":False,"error":{"code":"scope_rejected","message":str(error)}}
        except (ValueError,TypeError,KeyError,LookupError,RecursionError,OverflowError):
            return {"ok":False,"error":{"code":"invalid_request","message":"Invalid or unauthorized tool input"}}
        except Exception:
            return {"ok":False,"error":{"code":"execution_rejected","message":"Local research operation failed"}}
