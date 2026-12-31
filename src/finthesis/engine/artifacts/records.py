"""Typed, JSON-serializable financial research evidence; no executable payloads."""

from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Mapping

from ...core.research_spec import ComponentRef
from ..runtime.planner import ArtifactKind

SCHEMA_VERSION=1
_STATUSES=("ok","failed","skipped","pending")


def digest(value: object) -> bool:
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def text(value: object, name: str) -> None:
    if not isinstance(value,str) or not value.strip():
        raise ValueError(f"Expected nonempty {name}")


def utc(value: datetime | str) -> datetime:
    if isinstance(value,str):
        value=datetime.fromisoformat(value)
    if not isinstance(value,datetime) or value.utcoffset() is None:
        raise ValueError("Expected timezone-aware timestamp")
    return value.astimezone(timezone.utc)


def number(value: object, name: str) -> float:
    try:
        if isinstance(value,bool) or not isinstance(value,(Real,Decimal)):
            raise ValueError
        result=float(value)
    except (ValueError,TypeError,OverflowError) as error:
        raise ValueError(f"Expected finite numeric {name}") from error
    if not isfinite(result):
        raise ValueError(f"Expected finite numeric {name}")
    return result or 0.0


def plain(value):
    """Explicit canonical JSON conversion; never invokes arbitrary codecs."""
    if value is None or type(value) in (str,bool,int):
        return value
    if type(value) is float:
        return number(value,"JSON value")
    if isinstance(value,datetime):
        return utc(value).isoformat().replace("+00:00","Z")
    if isinstance(value,timedelta):
        return {"days":value.days,"seconds":value.seconds,"microseconds":value.microseconds}
    if isinstance(value,Decimal):
        if not value.is_finite() or not isfinite(float(value)) or (value and float(value)==0):
            raise ValueError("Nonfinite or unrepresentable decimal artifact value")
        result=format(value,"f")
        return (result.rstrip("0").rstrip(".") if "." in result else result) if value else "0"
    if is_dataclass(value) and not isinstance(value,type):
        return {f.name:plain(getattr(value,f.name)) for f in fields(value)
                if not (isinstance(value,EquityEvidence) and f.name=="accounting_payload" and value.accounting_payload is None)}
    if isinstance(value,Mapping):
        if any(not isinstance(key,str) for key in value):
            raise ValueError("Artifact object requires string keys")
        return {key:plain(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [plain(item) for item in value]
    raise ValueError("Artifact payload is not JSON data; supply an explicit safe codec")


def canonical(value) -> bytes:
    return json.dumps(plain(value),sort_keys=True,separators=(",",":"),ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _freeze(value):
    value=plain(value)
    if isinstance(value,dict):
        return MappingProxyType({key:_freeze(item) for key,item in value.items()})
    if isinstance(value,list):
        return tuple(_freeze(item) for item in value)
    return value


def _hashes(values, name):
    values=tuple(values)
    if any(not digest(value) for value in values) or len(set(values))!=len(values):
        raise ValueError(f"Expected unique SHA-256 {name}")
    return tuple(sorted(values))


@dataclass(frozen=True)
class ArtifactRef:
    kind: ArtifactKind
    digest: str
    size_bytes: int
    schema_version: int=SCHEMA_VERSION

    def __post_init__(self):
        if (self.kind not in ArtifactKind.__args__ or not digest(self.digest)
                or type(self.size_bytes) is not int or self.size_bytes<1
                or type(self.schema_version) is not int or self.schema_version!=SCHEMA_VERSION):
            raise ValueError("Invalid immutable artifact reference")


@dataclass(frozen=True)
class TaskIdentity:
    id: str
    version: str
    horizon: int
    horizon_unit: str
    calendar: str
    output_kind: str
    price_field: str
    parameters: Mapping[str,object] = field(default_factory=dict)

    def __post_init__(self):
        ref=ComponentRef("task",self.id,self.version,self.parameters)
        object.__setattr__(self,"parameters",ref.parameters)
        if type(self.horizon) is not int or self.horizon<1 or self.horizon_unit not in ("utc_day","session"):
            raise ValueError("Invalid task horizon")
        text(self.calendar,"calendar")
        text(self.price_field,"price field")
        if (self.horizon_unit=="utc_day")!=(self.calendar=="utc_daily"):
            raise ValueError("Task horizon/calendar mismatch")
        if self.output_kind not in ("point","probability","quantile"):
            raise ValueError("Invalid task output kind")


def _key(record):
    return record.asset,record.origin_at,record.target_end


def _key_validation(record) -> None:
    text(record.asset,"asset")
    object.__setattr__(record,"origin_at",utc(record.origin_at))
    object.__setattr__(record,"target_end",utc(record.target_end))
    if record.origin_at>=record.target_end:
        raise ValueError("Target must follow forecast origin")


def _status(record):
    if record.status not in _STATUSES:
        raise ValueError("Unknown evidence status")
    if record.status=="ok":
        if record.reason is not None:
            raise ValueError("Successful evidence cannot have failure reason")
    else:
        text(record.reason,"non-success evidence reason")


@dataclass(frozen=True)
class CohortRecord:
    asset: str
    origin_at: datetime
    target_end: datetime
    status: str="ok"
    reason: str | None=None

    def __post_init__(self):
        _key_validation(self)
        _status(self)


@dataclass(frozen=True)
class PredictionRecord:
    asset: str
    origin_at: datetime
    target_end: datetime
    status: str="ok"
    value: float | None=None
    quantiles: tuple[tuple[float,float],...]=()
    reason: str | None=None

    def __post_init__(self):
        _key_validation(self)
        _status(self)
        quantiles=tuple(sorted((number(q,"quantile level"),number(v,"quantile value")) for q,v in self.quantiles))
        if (len({q for q,_ in quantiles})!=len(quantiles)
                or any(not 0<q<1 for q,_ in quantiles)
                or any(a[1]>b[1] for a,b in zip(quantiles,quantiles[1:]))):
            raise ValueError("Invalid quantile output")
        object.__setattr__(self,"quantiles",quantiles)
        if self.status=="ok":
            if (self.value is None)==(not quantiles):
                raise ValueError("Expected exactly one scalar or quantile output")
            if self.value is not None:
                object.__setattr__(self,"value",number(self.value,"prediction"))
        elif self.value is not None or quantiles:
            raise ValueError("Non-success prediction cannot contain a value")


def _records(values, kind, key=_key):
    values=tuple(values)
    if any(not isinstance(value,kind) for value in values):
        raise ValueError("Unexpected evidence record type")
    if len({key(value) for value in values})!=len(values):
        raise ValueError("Duplicate evidence index")
    return tuple(sorted(values,key=key))


@dataclass(frozen=True)
class PredictionEvidence:
    task: TaskIdentity
    model_id: str
    model_version: str
    records: tuple[PredictionRecord,...]
    fit_cutoff: datetime | None=None
    checkpoint_digest: str | None=None
    snapshot_digests: tuple[str,...]=()

    def __post_init__(self):
        if not isinstance(self.task,TaskIdentity):
            raise ValueError("Expected TaskIdentity")
        ComponentRef("model",self.model_id,self.model_version)
        records=_records(self.records,PredictionRecord)
        object.__setattr__(self,"records",records)
        if self.fit_cutoff is not None:
            cutoff=utc(self.fit_cutoff)
            if any(r.origin_at<cutoff for r in records):
                raise ValueError("Prediction origin precedes fit cutoff")
            object.__setattr__(self,"fit_cutoff",cutoff)
        if self.checkpoint_digest is not None and not digest(self.checkpoint_digest):
            raise ValueError("Invalid checkpoint digest")
        object.__setattr__(self,"snapshot_digests",_hashes(self.snapshot_digests,"snapshot digests"))
        for r in records:
            if r.status!="ok":
                continue
            if self.task.output_kind=="quantile":
                if not r.quantiles:
                    raise ValueError("Task requires quantile prediction")
            elif r.value is None or (self.task.output_kind=="probability" and not 0<=r.value<=1):
                raise ValueError("Task-incompatible point/probability prediction")


@dataclass(frozen=True)
class LabelRecord:
    asset: str
    origin_at: datetime
    target_end: datetime
    settled_at: datetime
    value: float

    def __post_init__(self):
        _key_validation(self)
        object.__setattr__(self,"settled_at",utc(self.settled_at))
        if self.target_end>self.settled_at:
            raise ValueError("Label settles before target")
        object.__setattr__(self,"value",number(self.value,"label"))


@dataclass(frozen=True)
class LabelEvidence:
    task: TaskIdentity
    as_of: datetime
    records: tuple[LabelRecord,...]

    def __post_init__(self):
        if not isinstance(self.task,TaskIdentity):
            raise ValueError("Expected TaskIdentity")
        object.__setattr__(self,"as_of",utc(self.as_of))
        records=_records(self.records,LabelRecord)
        if any(r.settled_at>self.as_of for r in records):
            raise ValueError("Unsettled label evidence")
        if self.task.output_kind=="probability" and any(r.value not in (0,1) for r in records):
            raise ValueError("Direction label must be binary")
        object.__setattr__(self,"records",records)


@dataclass(frozen=True)
class EquityRecord:
    at: datetime
    available_at: datetime
    equity: float
    turnover: float
    costs: float
    exposure: float
    fees: float
    slippage: float

    def __post_init__(self):
        object.__setattr__(self,"at",utc(self.at))
        object.__setattr__(self,"available_at",utc(self.available_at))
        if self.available_at<self.at:
            raise ValueError("Equity availability precedes mark")
        for name in ("equity","turnover","costs","exposure","fees","slippage"):
            value=number(getattr(self,name),name)
            if value<0 or (name=="equity" and value<=0) or (name=="exposure" and value>1):
                raise ValueError("Invalid equity evidence")
            object.__setattr__(self,name,value)
        from math import isclose
        if not isclose(self.costs,self.fees+self.slippage,rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError("Equity cost components disagree")


@dataclass(frozen=True)
class EquityEvidence:
    asset: str
    calendar: str
    currency: str
    as_of: datetime
    records: tuple[EquityRecord,...]
    accounting_payload: Mapping[str,object] | None = None

    def __post_init__(self):
        for name in ("asset","calendar","currency"):
            text(getattr(self,name),name)
        object.__setattr__(self,"as_of",utc(self.as_of))
        records=_records(self.records,EquityRecord,key=lambda r:r.at)
        if not records or any(r.available_at>self.as_of for r in records):
            raise ValueError("Missing or unsettled equity evidence")
        first=records[0]
        if any(getattr(first,name)!=0 for name in ("turnover","costs","exposure","fees","slippage")):
            raise ValueError("Initial equity baseline must be uninvested and costless")
        object.__setattr__(self,"records",records)
        if self.accounting_payload is not None:
            payload = self.accounting_payload
            if not isinstance(payload, Mapping) or set(payload) != {"config","fills","ledger","dispositions"}:
                raise ValueError("Invalid extended accounting evidence")
            config=payload["config"]
            if (config["asset"],config["currency"],utc(config["as_of"]))!=(self.asset,self.currency,self.as_of):
                raise ValueError("Accounting payload scope differs from equity evidence")
            ledger=payload["ledger"]
            if len(ledger)!=len(records):
                raise ValueError("Accounting payload differs from equity roster")
            for point,record in zip(ledger, records):
                values=(point["equity"],point["turnover"],point["exposure"],point["fees"],point["slippage"])
                projection=tuple(number(Decimal(v),"accounting evidence") for v in values)
                if (utc(point["at"]),utc(point["available_at"]),projection)!=(record.at,record.available_at,
                        (record.equity,record.turnover,record.exposure,record.fees,record.slippage)):
                    raise ValueError("Extended accounting ledger differs from equity projection")
            object.__setattr__(self,"accounting_payload",_freeze(payload))


@dataclass(frozen=True)
class MetricRecord:
    name: str
    value: float | None
    unit: str
    direction: str
    sample_count: int
    reason: str | None=None
    evaluator_id: str | None=None
    evaluator_version: str | None=None

    def __post_init__(self):
        text(self.name,"metric name")
        text(self.unit,"metric unit")
        if self.direction not in ("higher","lower") or type(self.sample_count) is not int or self.sample_count<0:
            raise ValueError("Invalid metric direction/sample count")
        if self.value is None:
            text(self.reason,"undefined metric reason")
        else:
            if self.reason is not None or self.sample_count<1:
                raise ValueError("Defined metric must have evidence")
            object.__setattr__(self,"value",number(self.value,"metric"))
        if (self.evaluator_id is None)!=(self.evaluator_version is None):
            raise ValueError("Evaluator identity must be complete")
        if self.evaluator_id is not None:
            ComponentRef("evaluator",self.evaluator_id,self.evaluator_version)


@dataclass(frozen=True)
class MetricEvidence:
    """Complete expected cohort; status 'ok' means actually scored."""

    evidence_kind: str
    cohort: tuple[CohortRecord,...]
    metrics: tuple[MetricRecord,...]
    sources: tuple[ArtifactRef,...]
    calendar: str
    task: TaskIdentity | None=None
    currency: str | None=None
    policy_sha256: str | None=None
    policy: Mapping[str,object] | None=None

    def __post_init__(self):
        if (self.policy_sha256 is None)!=(self.policy is None):
            raise ValueError("Metric policy and exact digest must be supplied together")
        if self.policy is not None:
            if (not isinstance(self.policy,Mapping) or not digest(self.policy_sha256)
                    or sha256(canonical(self.policy)).hexdigest()!=self.policy_sha256):
                raise ValueError("Metric policy digest mismatch")
            object.__setattr__(self,"policy",_freeze(self.policy))
        text(self.calendar,"calendar")
        cohort=_records(self.cohort,CohortRecord)
        metrics=_records(self.metrics,MetricRecord,key=lambda r:r.name)
        sources=tuple(self.sources)
        if any(not isinstance(ref,ArtifactRef) for ref in sources) or len(set(sources))!=len(sources):
            raise ValueError("Invalid metric evidence sources")
        kinds={ref.kind for ref in sources}
        if self.evidence_kind=="forecast":
            if (not isinstance(self.task,TaskIdentity) or self.task.calendar!=self.calendar
                    or self.currency is not None or kinds!={"predictions","settled_labels"}):
                raise ValueError("Forecast metrics require task and prediction/label evidence")
        elif self.evidence_kind=="portfolio":
            text(self.currency,"portfolio currency")
            if self.task is not None or kinds!={"equity_ledger"}:
                raise ValueError("Portfolio metrics require equity evidence")
        else:
            raise ValueError("Unknown metric evidence kind")
        if len(sources)!=len(kinds):
            raise ValueError("Expected exactly one source per evidence kind")
        scored=sum(r.status=="ok" for r in cohort)
        if any(m.sample_count>scored or (m.value is not None and m.sample_count!=scored) for m in metrics):
            raise ValueError("Metric sample count differs from declared scored cohort")
        object.__setattr__(self,"cohort",cohort)
        object.__setattr__(self,"metrics",metrics)
        object.__setattr__(self,"sources",tuple(sorted(sources,key=lambda r:r.kind)))

    def cohort_sha256(self) -> str:
        return sha256(canonical(self.cohort)).hexdigest()


@dataclass(frozen=True)
class DatasetProvenance:
    input_key: str
    provider_id: str
    provider_version: str
    request_sha256: str
    snapshot_sha256: str
    source_sha256: str
    source_revision: str
    license: str
    calendar: str
    as_of: datetime

    def __post_init__(self):
        text(self.input_key,"dataset input key")
        ComponentRef("dataset",self.provider_id,self.provider_version)
        if not all(digest(value) for value in (self.request_sha256,self.snapshot_sha256,self.source_sha256)):
            raise ValueError("Expected immutable dataset provenance digests")
        for name in ("source_revision","license","calendar"):
            text(getattr(self,name),name)
        if self.license.strip().upper() in ("UNKNOWN","NONE","NOASSERTION"):
            raise ValueError("Explicit dataset license declaration required")
        object.__setattr__(self,"as_of",utc(self.as_of))


@dataclass(frozen=True)
class DatasetBindingEvidence:
    snapshots: tuple[DatasetProvenance,...]
    binding_sha256: str | None=None
    binding_payload: Mapping[str,object] | None=None

    def __post_init__(self):
        if (self.binding_sha256 is None)!=(self.binding_payload is None):
            raise ValueError("Binding payload and exact digest must be supplied together")
        if self.binding_payload is not None:
            if (not isinstance(self.binding_payload,Mapping) or not digest(self.binding_sha256)
                    or sha256(canonical(self.binding_payload)).hexdigest()!=self.binding_sha256):
                raise ValueError("Binding payload digest mismatch")
            object.__setattr__(self,"binding_payload",_freeze(self.binding_payload))
        snapshots=_records(self.snapshots,DatasetProvenance,
                           key=lambda s:(s.input_key,s.request_sha256))
        if not snapshots:
            raise ValueError("Dataset binding requires actual resolved provenance")
        object.__setattr__(self,"snapshots",snapshots)


@dataclass(frozen=True)
class CheckpointRecord:
    codec_id: str
    codec_version: str
    model_id: str
    model_version: str
    model_parameters: Mapping[str,object]
    task: TaskIdentity
    fit_cutoff: datetime
    training_cohort_sha256: str
    snapshot_digests: tuple[str,...]
    spec_sha256: str
    plan_sha256: str
    code_sha256: str
    state: Mapping[str,object]
    transform_state: Mapping[str,object] | None=None

    def __post_init__(self):
        text(self.codec_id,"explicit safe codec ID")
        text(self.codec_version,"codec version")
        ComponentRef("model",self.model_id,self.model_version)
        if not isinstance(self.task,TaskIdentity):
            raise ValueError("Expected TaskIdentity")
        object.__setattr__(self,"fit_cutoff",utc(self.fit_cutoff))
        for name in ("training_cohort_sha256","spec_sha256","plan_sha256","code_sha256"):
            if not digest(getattr(self,name)):
                raise ValueError("Expected immutable checkpoint provenance digest")
        object.__setattr__(self,"snapshot_digests",_hashes(self.snapshot_digests,"snapshot digests"))
        if not self.snapshot_digests:
            raise ValueError("Checkpoint requires training snapshot provenance")
        for name in ("model_parameters","state","transform_state"):
            value=getattr(self,name)
            if name=="transform_state" and value is None:
                continue
            if not isinstance(value,Mapping):
                raise ValueError("Checkpoint codec state must be plain JSON object")
            object.__setattr__(self,name,_freeze(value))


def decode_record(kind: ArtifactKind, payload):
    """Validate/parse the typed evidence kinds; no arbitrary decoder dispatch."""
    if kind not in ("dataset_binding","predictions","settled_labels","equity_ledger","metrics","checkpoint"):
        return plain(payload)
    if not isinstance(payload,Mapping):
        raise ValueError("Typed artifact payload must be an object")
    data=dict(payload)
    if kind=="dataset_binding":
        data["snapshots"]=tuple(DatasetProvenance(**item) for item in data["snapshots"])
        return DatasetBindingEvidence(**data)
    if kind=="equity_ledger":
        data["records"]=tuple(EquityRecord(**record) for record in data["records"])
        return EquityEvidence(**data)
    if kind=="metrics":
        if data.get("task") is not None:
            data["task"]=TaskIdentity(**data["task"])
        data["cohort"]=tuple(CohortRecord(**record) for record in data["cohort"])
        data["metrics"]=tuple(MetricRecord(**record) for record in data["metrics"])
        data["sources"]=tuple(ArtifactRef(**record) for record in data["sources"])
        return MetricEvidence(**data)
    data["task"]=TaskIdentity(**data["task"])
    if kind=="checkpoint":
        return CheckpointRecord(**data)
    if kind=="predictions":
        data["records"]=tuple(PredictionRecord(**record) for record in data["records"])
        return PredictionEvidence(**data)
    data["records"]=tuple(LabelRecord(**record) for record in data["records"])
    return LabelEvidence(**data)
