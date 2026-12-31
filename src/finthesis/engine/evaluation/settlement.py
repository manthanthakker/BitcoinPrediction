"""Final-only settlement of registered prospective receipts, never a model run."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import fmean

from ...components.datasets.market_provider import NoCapturedVintageError
from ...core.contracts import DataRequest, DatasetProvider
from ...core.label_contracts import LabelTask
from ..artifacts.records import (
    ArtifactRef, LabelEvidence, LabelRecord, PredictionEvidence, PredictionRecord, plain, utc, digest,
)
from ..inference.live import ProspectiveLedger, _BINDING_KEY
from ..pit import snapshot_rows, parse_snapshot
from ..training.handlers import read_forecast_binding, reference_component, _task_identity
from ..training.materialize import EPSILON, _metadata
from .independent import EvaluationReport, evaluate_forecast, persist_evaluation_report, _metric_sources


@dataclass(frozen=True)
class SettlementResult:
    protocol_sha256: str
    final_as_of: datetime
    predictions: ArtifactRef
    labels: ArtifactRef
    evaluation_report: ArtifactRef
    committed_slots: int
    missed_slots: int
    historical_backfills: int
    target_snapshots: tuple[ArtifactRef,...]

    def __post_init__(self):
        object.__setattr__(self,"final_as_of",utc(self.final_as_of))
        if (not digest(self.protocol_sha256) or self.predictions.kind!="predictions"
                or self.labels.kind!="settled_labels" or self.evaluation_report.kind!="comparison"
                or any(type(x) is not int or x<0 for x in (
                    self.committed_slots,self.missed_slots,self.historical_backfills))
                or self.historical_backfills!=0
                or any(ref.kind!="comparison" for ref in self.target_snapshots)
                or len(set(self.target_snapshots))!=len(self.target_snapshots)):
            raise ValueError("Invalid prospective settlement evidence identity")

    @classmethod
    def from_dict(cls,raw):
        raw=dict(raw)
        for name in ("predictions","labels","evaluation_report"):
            raw[name]=ArtifactRef(**raw[name])
        raw["final_as_of"]=utc(raw["final_as_of"])
        raw["target_snapshots"]=tuple(ArtifactRef(**ref) for ref in raw["target_snapshots"])
        return cls(**raw)


def _collect(ledger,target_loader,resolver):
    """Reconstruct exact roster and labels only from immutable receipts/targets."""
    protocol=ledger.protocol
    cutoff=protocol.evaluation.as_of
    spec=protocol.spec
    data,task=spec.plan.data,spec.plan.task
    model=spec.plan.model
    adapter=resolver(task.component)
    if not isinstance(adapter,LabelTask):
        raise ValueError("Trusted task must support exact label construction")
    definition=adapter.define(protocol.request())
    identity=_task_identity(task,definition)
    protocol.evaluation.check_task(identity)
    predictions,labels=[],[]
    origin_digests=set()
    target_digests=set()
    fit_cutoff=None
    if spec.plan.checkpoint is not None:
        fit_cutoff=ledger.store.read_record(ledger.store.resolve("checkpoint",spec.plan.checkpoint)).fit_cutoff
    committed=missed=0
    for close in protocol.origin_closes:
        target=protocol.target(close)
        receipt=ledger.receipt(close)
        if receipt is None:
            missed+=1
            # A missed slot has no actual decision receipt; use its declared
            # deadline solely for the skipped roster key, never as a forecast.
            predictions.extend(PredictionRecord(asset,protocol.deadline(close),target,
                               "skipped",reason="No timely prospective receipt")
                               for asset in sorted(data.assets))
            continue
        committed+=1
        bound=read_forecast_binding(ledger.store,receipt.binding,_BINDING_KEY)
        evidence=ledger.store.read_record(receipt.prediction)
        if evidence.task!=identity or evidence.checkpoint_digest!=spec.plan.checkpoint:
            raise ValueError("Committed prediction identity differs from protocol")
        if fit_cutoff!=evidence.fit_cutoff:
            raise ValueError("Committed fit cutoff changed")
        predictions.extend(evidence.records)
        origin_digests.update(evidence.snapshot_digests)
        if not any(row.status=="ok" for row in evidence.records):
            continue
        # Request exactly this target, as of the sealed final cutoff, never
        # latest data or a refreshed origin. The caller captures beforehand.
        query=DataRequest(tuple(sorted(data.assets)),target,target+EPSILON,cutoff,spec.calendar)
        loaded=target_loader(query)
        if loaded is None:
            continue  # Explicit absent evidence; no inference or imputation.
        snap,snapshot_ref=loaded
        rows=snapshot_rows(snap,query,(target,),complete=False)
        _metadata(snap,data)
        if snap.metadata.availability_policy!="receipt_time_only_no_historical_vintage_or_corporate_actions":
            raise ValueError("Settlement requires actual receipt-time data")
        target_digests.add(snapshot_ref)
        origin=bound.origins[0]
        originals={(row.asset,row.observed_at):row for row in origin.snapshot.observations}
        for row in evidence.records:
            if row.status!="ok":
                continue
            future=rows.get((row.asset,target))
            if future is None:
                continue
            if future.available_at>cutoff:
                raise ValueError("Unsettled target passed snapshot validation")
            original=originals[(row.asset,close)]
            records=adapter.labels(definition.request,(original,future),cutoff,
                                   calendar=bound.policy.schedule(),price_field=task.price_field)
            if len(records)!=1 or (records[0].asset,records[0].origin_at,records[0].target_end)!=(
                    row.asset,row.origin_at,row.target_end):
                raise ValueError("Settled label differs from exact committed forecast endpoint")
            item=records[0]
            labels.append(LabelRecord(item.asset,item.origin_at,item.target_end,item.settled_at,item.value))
    pred=PredictionEvidence(identity,model.id,model.version,tuple(predictions),
                            fit_cutoff,spec.plan.checkpoint,tuple(sorted(origin_digests)))
    label=LabelEvidence(identity,cutoff,tuple(labels))
    return pred,label,committed,missed,tuple(sorted(target_digests,key=lambda ref:ref.digest))


def _verify(ledger,result,resolver):
    protocol=ledger.protocol
    cutoff=protocol.evaluation.as_of
    if result.protocol_sha256!=protocol.fingerprint() or result.final_as_of!=cutoff:
        raise ValueError("Settlement protocol identity mismatch")
    targets={}
    for ref in result.target_snapshots:
        payload=ledger.store.read(ref)
        if (not isinstance(payload,dict) or set(payload)!={"kind","snapshot"}
                or payload["kind"]!="prospective_target_snapshot"):
            raise ValueError("Invalid target snapshot artifact")
        snap=parse_snapshot(payload["snapshot"])
        if snap.request.start in targets:
            raise ValueError("Duplicate settled target snapshot")
        targets[snap.request.start]=(snap,ref)
    pred,label,committed,missed,refs=_collect(ledger,lambda query:targets.get(query.start),resolver)
    if ((result.committed_slots,result.missed_slots,result.target_snapshots)!=(committed,missed,refs)
            or ledger.store.read_record(result.predictions)!=pred
            or ledger.store.read_record(result.labels)!=label):
        raise ValueError("Settlement roster, counts or labels differ from immutable receipts")
    saved=ledger.store.read(result.evaluation_report)
    if (not isinstance(saved,dict) or set(saved)!={"report_kind","report"}
            or saved["report_kind"]!="independent_evaluation"):
        raise ValueError("Invalid prospective evaluation report")
    diagnostic=saved["report"]
    metric=ArtifactRef(**diagnostic["metric_ref"])
    _,_,sources,cohort,scored=_metric_sources(ledger.store,metric,protocol.evaluation)
    if sources!={"predictions":result.predictions,"settled_labels":result.labels}:
        raise ValueError("Settlement evaluation references different prediction/label evidence")
    counts=tuple((status,sum(row.status==status for row in cohort))
                 for status in ("ok","failed","skipped","pending"))
    warnings=[]
    if len(scored)!=len(cohort):
        warnings.append("Some expected predictions were not scored; no outcomes were imputed.")
    actual=nominal=width=None
    if pred.task.output_kind=="quantile":
        bounds=protocol.evaluation.coverage_bounds
        nominal=bounds[1]-bounds[0]
        actual=fmean(row["coverage_error"] for row in scored.values()) if scored else None
        width=fmean(row["interval_width"] for row in scored.values()) if scored else None
        warnings.append("Approximate CRPS uses frozen-grid trapezoidal pinball integration and constant endpoint tails.")
    warnings.append("Source run resource usage not supplied; unknown, not zero.")
    expected=EvaluationReport(metric,protocol.evaluation.fingerprint(),len(cohort),len(scored),
                              counts,actual,nominal,width,None,tuple(warnings))
    if plain(expected)!=diagnostic:
        raise ValueError("Settlement evaluation diagnostics differ from verified evidence")
    return result


def settle_prospective(ledger:ProspectiveLedger,provider:DatasetProvider,*,authorized:bool,
                       resolver=reference_component)->SettlementResult:
    """Use only captures available at frozen final cutoff.

    No intermediate scoring; absent maturity remains pending and a missed slot
    cannot be retroactively issued. Original origin price is always retained
    from its receipt even if subsequently corrected by the provider.
    """
    if authorized is not True:
        raise ValueError("Explicit prospective settlement authorization required")
    ledger._registration()
    protocol=ledger.protocol
    cutoff=protocol.evaluation.as_of
    if utc(ledger.clock())<cutoff:
        raise ValueError("Interim outcomes are sealed until frozen final cutoff")
    pointer=ledger.folder/"settlement.json"
    saved=ledger._read_pointer(pointer)
    if saved is not None:
        if saved.kind!="comparison":
            raise ValueError("Invalid prospective settlement pointer")
        result=SettlementResult.from_dict(ledger.store.read(saved))
        return _verify(ledger,result,resolver)

    def target_loader(query):
        try:
            snap=provider.snapshot(query)
        except NoCapturedVintageError:
            return None  # Only typed absence; corruption propagates.
        ref=ledger.store.put("comparison",{"kind":"prospective_target_snapshot","snapshot":plain(snap)})
        return snap,ref

    pred_evidence,label_evidence,committed,missed,target_refs=_collect(ledger,target_loader,resolver)
    pred=ledger.store.put("predictions",pred_evidence)
    label=ledger.store.put("settled_labels",label_evidence)
    report=evaluate_forecast(ledger.store,pred,label,protocol.evaluation)
    report_ref=persist_evaluation_report(ledger.store,report)
    result=SettlementResult(protocol.fingerprint(),cutoff,pred,label,report_ref,committed,missed,0,target_refs)
    _verify(ledger,result,resolver)
    ref=ledger.store.put("comparison",plain(result))
    ledger._put_pointer(pointer,ref)
    return result
