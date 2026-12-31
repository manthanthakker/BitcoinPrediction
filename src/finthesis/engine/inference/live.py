"""Explicitly authorized local prospective forecast receipts.

No trading API, scheduler, or automatic capture. A trusted local clock and
runtime issue receipts after inference and before target maturity. This is
local reproducibility evidence, not externally notarized proof of time.
Historical/offline prediction artifacts cannot be imported as live receipts.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Callable

from ...components.tasks.targets import target_end
from ...core.contracts import DataRequest, DatasetProvider, TaskRequest
from ...core.research_spec import InferPlan, ResearchSpec, TimeRange
from ...core.registry import Registry
from ..artifacts.records import ArtifactRef, PredictionEvidence, canonical, plain, utc, digest
from ..artifacts.store import ArtifactStore, _mkdir, _publish, _read_bytes, _json
from ..evaluation.independent import EvaluationPolicy
from ..pit import snapshot_rows
from ..runtime.executor import LocalExecutor, LocalRunStore
from ..runtime.planner import compile_plan
from ..training.handlers import (
    ForecastHandlers, persist_forecast_binding, read_forecast_binding, reference_component,
    _task_identity,
)
from ..training.materialize import (
    BoundForecastData, ForecastOrigin, ForecastPolicy, OriginSnapshot, EPSILON, fingerprint,
)

_BINDING_KEY="dataset:root.bind-data"


def _now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class ProspectiveProtocol:
    """Frozen study roster, model/recipe identity and final-only scoring policy."""
    spec: ResearchSpec
    origin_closes: tuple[datetime,...]
    commit_lag_seconds: int
    session_closes: tuple[datetime,...]
    code_sha256: str
    evaluation: EvaluationPolicy
    weights_sha256: str|None=None

    def __post_init__(self):
        if (not isinstance(self.spec,ResearchSpec) or not isinstance(self.spec.plan,InferPlan)
                or self.spec.plan.mode!="live" or self.spec.budget.allow_network):
            raise ValueError("Prospective protocol requires a live inference spec with offline execution budget")
        if not digest(self.code_sha256) or (self.weights_sha256 is not None and not digest(self.weights_sha256)):
            raise ValueError("Explicit trusted runtime/weight identity required")
        if self.spec.plan.checkpoint is not None and not digest(self.spec.plan.checkpoint):
            raise ValueError("Pin checkpoint content digest before registration")
        if "checkpoint_path" in self.spec.plan.model.parameters and self.weights_sha256 is None:
            raise ValueError("External model weights require explicit pinned digest")
        if type(self.commit_lag_seconds) is not int or self.commit_lag_seconds<1:
            raise ValueError("Explicit positive bounded commit lag required")
        origins=tuple(utc(x) for x in self.origin_closes)
        sessions=tuple(utc(x) for x in self.session_closes)
        if not origins or any(a>=b for a,b in zip(origins,origins[1:])):
            raise ValueError("Expected exact chronological unique origin roster")
        object.__setattr__(self,"origin_closes",origins)
        object.__setattr__(self,"session_closes",sessions)
        if not isinstance(self.evaluation,EvaluationPolicy) or self.evaluation.as_of!=self.spec.as_of:
            raise ValueError("Exact final evaluation cutoff must equal protocol cutoff")
        data=self.spec.plan.data
        if any(not data.interval.start<=close<data.interval.end for close in origins):
            raise ValueError("Origin roster outside declared data scope")
        for close in origins:
            end=self.target(close)
            if not close+timedelta(seconds=self.commit_lag_seconds)<end<=self.spec.as_of:
                raise ValueError("Commit window must end before target and final cutoff")

    def request(self):
        task=self.spec.plan.task
        return TaskRequest(task.component.id,task.horizon,task.horizon_unit,self.spec.calendar)

    def policy(self,close,decision):
        return ForecastPolicy((ForecastOrigin(close,decision),),self.spec.calendar,self.session_closes)

    def target(self,close):
        policy=self.policy(close,close)
        end=target_end(self.request(),close,policy.schedule())
        if end is None:
            raise ValueError("Prospective target endpoint must be known from frozen calendar")
        return end

    def deadline(self,close):
        return close+timedelta(seconds=self.commit_lag_seconds)

    def payload(self):
        return {"spec":self.spec.to_dict(),"origin_closes":plain(self.origin_closes),
                "commit_lag_seconds":self.commit_lag_seconds,"session_closes":plain(self.session_closes),
                "code_sha256":self.code_sha256,"evaluation":plain(self.evaluation),
                "weights_sha256":self.weights_sha256,"interim":"sealed_final_only"}

    def fingerprint(self):
        return fingerprint(self.payload())


@dataclass(frozen=True)
class ForecastReceipt:
    protocol_sha256: str
    close_at: datetime
    committed_at: datetime
    mode: str
    run_id: str
    attempt: int
    binding: ArtifactRef
    prediction: ArtifactRef

    def __post_init__(self):
        object.__setattr__(self,"close_at",utc(self.close_at))
        object.__setattr__(self,"committed_at",utc(self.committed_at))
        if (not digest(self.protocol_sha256) or self.mode!="prospective_local_receipt"
                or not digest(self.run_id) or type(self.attempt) is not int or self.attempt<1
                or self.binding.kind!="dataset_binding" or self.prediction.kind!="predictions"):
            raise ValueError("Invalid prospective receipt")

    @classmethod
    def from_dict(cls,raw):
        raw=dict(raw)
        for name in ("binding","prediction"):
            raw[name]=ArtifactRef(**raw[name])
        return cls(**raw)


class ProspectiveLedger:
    """Local immutable protocol and receipt pointers backed by verified artifacts.

    The store is a trusted private workspace (use no vendor data without
    retention rights). Clock injection is for deterministic tests or trusted
    application infrastructure only; user-supplied timestamps are not accepted.
    """
    def __init__(self,store:ArtifactStore,protocol:ProspectiveProtocol,*,clock:Callable=_now):
        self.store=store
        self.protocol=protocol
        self.clock=clock
        self.root=store.root/"prospective"
        self.folder=self.root/protocol.fingerprint()

    def _read_pointer(self,path):
        if path.is_symlink():
            raise ValueError("Unsafe prospective pointer")
        if not path.exists():
            return None
        raw=_read_bytes(path)
        payload=_json(raw)
        if canonical(payload)!=raw:
            raise ValueError("Invalid prospective pointer")
        return ArtifactRef(**payload)

    def _put_pointer(self,path,ref):
        _publish(path,canonical(ref))

    def _registration(self):
        if self.root.is_symlink() or self.folder.is_symlink():
            raise ValueError("Unsafe prospective directory")
        ref=self._read_pointer(self.folder/"registration.json")
        if ref is None:
            raise ValueError("Protocol must be registered before issue")
        payload=self.store.read(ref)
        if (ref.kind!="comparison" or set(payload)!={"kind","protocol","registered_at"}
                or payload["kind"]!="prospective_registration" or payload["protocol"]!=self.protocol.payload()
                or utc(payload["registered_at"])>=self.protocol.origin_closes[0]):
            raise ValueError("Invalid or late prospective registration")
        return ref,utc(payload["registered_at"])

    def register(self,*,authorized:bool,verify_weights:Callable|None=None):
        if authorized is not True:
            raise ValueError("Explicit prospective research authorization required")
        _mkdir(self.root); _mkdir(self.folder)
        if (self.folder/"registration.json").exists():
            return self._registration()[0]
        now=utc(self.clock())
        if now>=self.protocol.origin_closes[0]:
            raise ValueError("Cannot register after the first prospective origin")
        if self.protocol.weights_sha256 is not None and (
                verify_weights is None or verify_weights(self.protocol.spec.plan.model)!=self.protocol.weights_sha256):
            raise ValueError("Pinned model weight identity must be verified at registration")
        checkpoint=self.protocol.spec.plan.checkpoint
        if checkpoint is not None:
            record=self.store.read_record(self.store.resolve("checkpoint",checkpoint))
            model=self.protocol.spec.plan.model
            if (record.model_id!=model.id or record.model_version!=model.version
                    or record.model_parameters!=model.parameters or record.fit_cutoff>now):
                raise ValueError("Checkpoint must match pinned model and be fitted before registration")
        ref=self.store.put("comparison",{"kind":"prospective_registration",
                            "protocol":self.protocol.payload(),"registered_at":now})
        self._put_pointer(self.folder/"registration.json",ref)
        return self._registration()[0]

    def _slot(self,close):
        close=utc(close)
        if close not in self.protocol.origin_closes:
            raise ValueError("Unexpected prospective origin")
        return close,self.folder/(fingerprint(close)+".json")

    def receipt(self,close):
        _,registered=self._registration()
        close,path=self._slot(close)
        ref=self._read_pointer(path)
        if ref is None:
            return None
        if ref.kind!="comparison":
            raise ValueError("Invalid receipt pointer")
        receipt=ForecastReceipt.from_dict(self.store.read(ref))
        if (receipt.protocol_sha256!=self.protocol.fingerprint() or receipt.close_at!=close
                or not registered<close<=receipt.committed_at<=self.protocol.deadline(close)):
            raise ValueError("Invalid receipt chronology/protocol")
        bound=read_forecast_binding(self.store,receipt.binding,_BINDING_KEY)
        pred=self.store.read_record(receipt.prediction)
        manifest=self.store.read_manifest(receipt.run_id,receipt.attempt)
        leaf=ResearchSpec.from_dict(_json(manifest.plan_json.encode())["spec"])
        expected=self._leaf(bound.as_of,close)
        target=self.protocol.target(close)
        slot=bound.origins[0]
        expected_keys={(asset,slot.origin.decision_at,target) for asset in expected.plan.data.assets}
        if (leaf!=expected or manifest.status!="succeeded"
                or manifest.record.code_sha256!=self.protocol.code_sha256
                or not isinstance(pred,PredictionEvidence)
                or pred.task!=_task_identity(bound.task,bound.definition)
                or pred.model_id!=expected.plan.model.id or pred.model_version!=expected.plan.model.version
                or pred.checkpoint_digest!=expected.plan.checkpoint
                or {(r.asset,r.origin_at,r.target_end) for r in pred.records}!=expected_keys
                or pred.snapshot_digests!=(slot.snapshot.metadata.snapshot_sha256,)
                or tuple(item.origin.close_at for item in bound.origins)!=(close,)
                or bound.label_snapshots
                or slot.snapshot.metadata.availability_policy!="receipt_time_only_no_historical_vintage_or_corporate_actions"
                or bound.as_of>receipt.committed_at or bound.origins[0].origin.decision_at<registered
                or utc(manifest.record.attempts[0].transitions[0].at)<bound.as_of
                or utc(manifest.record.latest_attempt.transitions[-1].at)>receipt.committed_at
                or not any(value==receipt.binding for _,value in manifest.inputs)
                or not any(item.artifact==receipt.prediction and item.attempt==receipt.attempt
                           for item in manifest.outputs)):
            raise ValueError("Receipt is not linked to the exact pinned prospective run")
        return receipt

    def _leaf(self,now,close):
        # The trusted inference kernel executes a frozen offline snapshot.
        # Prospective semantics come from this registration/receipt, never the
        # caller's mode string. No model/provider has access to future labels.
        spec=self.protocol.spec
        data=replace(spec.plan.data,interval=TimeRange(spec.plan.data.interval.start,close+EPSILON))
        return replace(spec,as_of=now,
                       plan=replace(spec.plan,data=data,mode="offline"))

    def issue(self,close,provider:DatasetProvider,registry:Registry,*,authorized:bool,
              resolver=reference_component,codecs=None,verify_weights:Callable|None=None):
        if authorized is not True:
            raise ValueError("Explicit prospective research authorization required")
        _,registered=self._registration()
        close,path=self._slot(close)
        existing=self.receipt(close)
        if existing is not None:
            return existing
        now=utc(self.clock())
        if not registered<close<now<=self.protocol.deadline(close):
            raise ValueError("Outside prospective commit window; no retrospective backfill")
        spec=self._leaf(now,close)
        plan=compile_plan(spec,registry)
        leaf=plan.spec
        if leaf!=spec:
            raise ValueError("Register fully normalized parameters before prospective issuance")
        task=resolver(leaf.plan.task.component)
        defined=task.define(self.protocol.request())
        identity=_task_identity(leaf.plan.task,defined)
        self.protocol.evaluation.check_task(identity)
        if self.protocol.weights_sha256 is not None:
            if verify_weights is None or verify_weights(leaf.plan.model)!=self.protocol.weights_sha256:
                raise ValueError("Pinned model weight identity was not verified")
        query=DataRequest(tuple(sorted(leaf.plan.data.assets)),leaf.plan.data.interval.start,
                          leaf.plan.data.interval.end,now,leaf.calendar)
        policy=self.protocol.policy(close,close)
        snap=provider.snapshot(query)
        rows=snapshot_rows(snap,query,policy.closes(query.start,query.end))
        arrivals={rows[(asset,close)].available_at for asset in query.assets}
        if len(arrivals)!=1:
            raise ValueError("Expected one shared actual origin receipt for all assets")
        decision=arrivals.pop()
        if not close<=decision<=now or decision<=registered:
            raise ValueError("Invalid live origin receipt chronology")
        if (snap.metadata is None
                or snap.metadata.availability_policy!="receipt_time_only_no_historical_vintage_or_corporate_actions"):
            raise ValueError("Live issue requires receipt-time provider provenance; historical cache is not live")
        policy=self.protocol.policy(close,decision)
        # Re-read exact as-of capture. A provider may not replace earlier
        # information with a later corrected vintage.
        query=replace(query,as_of=decision)
        frozen=provider.snapshot(query)
        old=snapshot_rows(frozen,query,policy.closes(query.start,query.end))
        if (old!=rows or frozen.metadata is None
                or frozen.metadata.availability_policy!=snap.metadata.availability_policy
                or frozen.metadata.source_sha256!=snap.metadata.source_sha256):
            raise ValueError("Origin receipt revision changed")
        bound=BoundForecastData(leaf.plan.data,leaf.plan.task,defined,now,policy,
                                (OriginSnapshot(ForecastOrigin(close,decision),frozen,self.protocol.target(close)),))
        binding=persist_forecast_binding(self.store,bound,_BINDING_KEY)
        handlers=ForecastHandlers(self.store,code_sha256=self.protocol.code_sha256,
                                  resolve_component=resolver,codecs=codecs,registry=registry)
        executor=LocalExecutor(LocalRunStore(self.folder/"runtime"),registry,handlers.handlers(),
                               code_sha256=self.protocol.code_sha256)
        inputs={_BINDING_KEY:self.store.artifact_value(binding)}
        if leaf.plan.checkpoint is not None:
            checkpoint=self.store.resolve("checkpoint",leaf.plan.checkpoint)
            inputs[f"external:checkpoint:{checkpoint.digest}"]=self.store.artifact_value(checkpoint)
        result=executor.submit(plan,inputs)
        if result.record.status!="succeeded":
            self.store.publish_run(plan,result.record)
            raise ValueError("Prospective inference run failed; no fabricated prediction")
        self.store.publish_run(plan,result.record)
        output=next(output for stage in result.record.latest_attempt.stages
                    if stage.stage_id=="root.predict" for output in stage.outputs
                    if output.port=="result" and output.kind=="predictions")
        prediction=self.store.resolve("predictions",output.digest)
        committed=utc(self.clock())
        if not now<=committed<=self.protocol.deadline(close) or committed>=self.protocol.target(close):
            raise ValueError("Inference completed too late; no prospective receipt")
        receipt=ForecastReceipt(self.protocol.fingerprint(),close,committed,"prospective_local_receipt",
                                result.record.run_id,result.record.latest_attempt.number,binding,prediction)
        ref=self.store.put("comparison",plain(receipt))
        self._put_pointer(path,ref)
        return self.receipt(close)
