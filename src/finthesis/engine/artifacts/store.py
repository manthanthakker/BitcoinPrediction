"""Local content-addressed artifact store and immutable terminal run manifests.

Publication is atomic and non-overwriting. A crash may leave unreferenced
content, never a partially published manifest. Verified manifests are the
source of truth; the run index is rebuilt from them, not a mutable cache.
The executor lifecycle journal remains separate. No pickle or dynamic
decoder/import is used. Secret scanning is a fail-closed guard for recognizable
credentials, not a guarantee that arbitrary application strings are nonsensitive.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Mapping

from ...core.research_spec import ComponentRef, ResearchSpec
from ..runtime.executor import ArtifactValue, RunRecord
from ..runtime.planner import ArtifactKind, ArtifactPort, ExecutionPlan, Stage, StageInput, validate_graph
from .records import (
    ArtifactRef, CheckpointRecord, DatasetBindingEvidence, DatasetProvenance,
    EquityEvidence, LabelEvidence, MetricEvidence, PredictionEvidence,
    canonical, decode_record, digest, plain, utc,
)

_SECRET_KEYS=frozenset(("password","passwd","secret","clientsecret","apikey","accesstoken",
                        "refreshtoken","token","authorization","cookie","setcookie",
                        "privatekey","credential","credentials","sessiontoken"))
_SECRET_TEXT=re.compile(
    r"(?i)(?:\bBearer\s+[^\s,;]+|(?:sk-|ghp_|github_pat_)[A-Za-z0-9_-]{12,}"
    r"|\bAKIA[A-Z0-9]{16}\b|https?://[^\s/@:]+:[^\s/@]+@"
    r"|[?&](?:api[_-]?key|token|password|secret|credential)=)"
)
_NAME=re.compile(r"^[1-9][0-9]*\.json$")


class ArtifactError(ValueError):
    """Malformed, corrupt, conflicting or unsafe local artifact evidence."""


def _safe(value):
    if isinstance(value,Mapping):
        for key,item in value.items():
            normalized=re.sub(r"[^a-z0-9]","",key.lower())
            if normalized in _SECRET_KEYS:
                raise ArtifactError("Sensitive metadata key is not permitted in artifacts")
            _safe(item)
    elif isinstance(value,(tuple,list)):
        for item in value:
            _safe(item)
    elif isinstance(value,str) and _SECRET_TEXT.search(value):
        raise ArtifactError("Potential credential text is not permitted in artifacts")


def _json(data: bytes):
    def unique(pairs):
        values={}
        for key,value in pairs:
            if key in values:
                raise ArtifactError("Duplicate JSON key in stored artifact")
            values[key]=value
        return values
    def invalid(_):
        raise ArtifactError("Nonfinite JSON constant in stored artifact")
    try:
        return json.loads(data,object_pairs_hook=unique,parse_constant=invalid)
    except (UnicodeError,json.JSONDecodeError) as error:
        raise ArtifactError("Invalid stored JSON artifact") from error


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sync_dir(path: Path):
    if hasattr(os,"O_DIRECTORY"):
        fd=os.open(path,os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _mkdir(path: Path):
    if path.is_symlink():
        raise ArtifactError("Artifact directory cannot be a symbolic link")
    if not path.exists():
        path.mkdir(exist_ok=True)
        _sync_dir(path.parent)
    if not path.is_dir():
        raise ArtifactError("Artifact directory is invalid")


def _read_bytes(path: Path) -> bytes:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ArtifactError("Artifact must be an ordinary file")
    try:
        return path.read_bytes()
    except FileNotFoundError as error:
        raise ArtifactError("Referenced artifact is missing") from error


def _publish(path: Path, data: bytes):
    """Atomic no-clobber publication; concurrent identical puts are idempotent."""
    temporary=None
    try:
        with NamedTemporaryFile(mode="wb",dir=path.parent,prefix=".pending-",delete=False) as file:
            temporary=Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary,path)
        except FileExistsError:
            if _read_bytes(path)!=data:
                raise ArtifactError("Immutable artifact identity conflicts with existing bytes")
        _sync_dir(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class StoredOutput:
    attempt: int
    stage_id: str
    port: str
    artifact: ArtifactRef

    def __post_init__(self):
        if (type(self.attempt) is not int or self.attempt<1 or not isinstance(self.stage_id,str)
                or not self.stage_id or not isinstance(self.port,str) or not self.port
                or not isinstance(self.artifact,ArtifactRef)):
            raise ArtifactError("Invalid stored output identity")


@dataclass(frozen=True)
class RunManifest:
    """Immutable terminal snapshot of executor history plus verified provenance."""

    record: RunRecord
    plan_json: str
    spec_sha256: str
    inputs: tuple[tuple[str,ArtifactRef],...]
    outputs: tuple[StoredOutput,...]
    datasets: tuple[DatasetProvenance,...]
    fit_cutoffs: tuple[tuple[int,str,str],...]
    schema_version: int=1

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version!=1:
            raise ArtifactError("Unsupported run manifest schema")
        if not isinstance(self.record,RunRecord) or not self.record.attempts or self.record.status not in (
                "succeeded","failed","cancelled"):
            raise ArtifactError("Run manifest requires a terminal executor record")
        if not isinstance(self.plan_json,str) or _sha(self.plan_json.encode("utf-8"))!=self.record.plan_sha256:
            raise ArtifactError("Run manifest plan digest mismatch")
        plan=_json(self.plan_json.encode("utf-8"))
        _safe(plan)
        expected_run=_sha(canonical({"plan":self.record.plan_sha256,"code_sha256":self.record.code_sha256,
                                     "input_digests":dict(self.record.input_digests)}))
        if self.record.run_id!=expected_run:
            raise ArtifactError("Run manifest idempotency identity mismatch")
        if canonical(plan).decode("utf-8")!=self.plan_json:
            raise ArtifactError("Run plan is not canonical")
        try:
            spec=ResearchSpec.from_dict(plan["spec"])
        except (TypeError,ValueError,KeyError) as error:
            raise ArtifactError("Invalid saved research specification") from error
        if self.spec_sha256!=spec.fingerprint():
            raise ArtifactError("Run manifest spec digest mismatch")
        inputs=tuple(sorted(self.inputs,key=lambda item:item[0]))
        if any(not isinstance(ref,ArtifactRef) for _,ref in inputs) or tuple(
                (key,ref.digest) for key,ref in inputs)!=self.record.input_digests:
            raise ArtifactError("Run manifest input digest mismatch")
        expected={(attempt.number,stage.stage_id,ref.port):(ref.kind,ref.digest)
                  for attempt in self.record.attempts for stage in attempt.stages for ref in stage.outputs}
        outputs=tuple(sorted(self.outputs,key=lambda item:(item.attempt,item.stage_id,item.port)))
        actual={(item.attempt,item.stage_id,item.port):(item.artifact.kind,item.artifact.digest) for item in outputs}
        if len(actual)!=len(outputs) or actual!=expected:
            raise ArtifactError("Run manifest output references differ from executor records")
        if any(not isinstance(item,DatasetProvenance) for item in self.datasets):
            raise ArtifactError("Invalid dataset provenance")
        cutoffs=tuple(sorted((attempt,stage,utc(cutoff).isoformat().replace("+00:00","Z"))
                             for attempt,stage,cutoff in self.fit_cutoffs))
        if len({(attempt,stage) for attempt,stage,_ in cutoffs})!=len(cutoffs):
            raise ArtifactError("Duplicate fitted checkpoint provenance")
        object.__setattr__(self,"inputs",inputs)
        object.__setattr__(self,"outputs",outputs)
        object.__setattr__(self,"datasets",tuple(self.datasets))
        object.__setattr__(self,"fit_cutoffs",cutoffs)

    @property
    def run_id(self): return self.record.run_id

    @property
    def attempt(self): return self.record.latest_attempt.number

    @property
    def status(self): return self.record.status

    @classmethod
    def from_dict(cls,data):
        values=dict(data)
        values["record"]=RunRecord.from_dict(values["record"])
        values["inputs"]=tuple((key,ArtifactRef(**ref)) for key,ref in values["inputs"])
        values["outputs"]=tuple(StoredOutput(item["attempt"],item["stage_id"],item["port"],
                                             ArtifactRef(**item["artifact"])) for item in values["outputs"])
        values["datasets"]=tuple(DatasetProvenance(**item) for item in values["datasets"])
        return cls(**values)


@dataclass(frozen=True)
class RunIndexEntry:
    run_id: str
    attempt: int
    status: str
    spec_sha256: str
    plan_sha256: str
    code_sha256: str
    manifest_sha256: str


class ArtifactStore:
    """Explicit local artifact root; relative names derive from validated hashes."""

    def __init__(self,root: str|Path, *, read_only: bool=False):
        root=Path(root)
        if root.is_symlink():
            raise ArtifactError("Artifact root cannot be a symbolic link")
        if type(read_only) is not bool:
            raise ArtifactError("Explicit read-only mode must be boolean")
        self.read_only=read_only
        if not read_only:
            root.mkdir(parents=True,exist_ok=True)
        self.root=root.resolve()
        self.content=self.root/"content"
        self.runs=self.root/"runs"
        if read_only:
            if any(path.is_symlink() or not path.is_dir() for path in (self.root,self.content,self.runs)):
                raise ArtifactError("Read-only artifact store requires an existing trusted workspace")
        else:
            _mkdir(self.content)
            _mkdir(self.runs)

    def _writable(self):
        if self.read_only:
            raise ArtifactError("Artifact store is read-only")

    def _artifact_path(self,kind:ArtifactKind,checksum:str,*,create=False) -> Path:
        if kind not in ArtifactKind.__args__ or not digest(checksum):
            raise ArtifactError("Invalid artifact path identity")
        folder=self.content/kind
        if self.content.is_symlink() or folder.is_symlink():
            raise ArtifactError("Artifact directory cannot be a symbolic link")
        if create:
            self._writable()
            _mkdir(folder)
        return folder/f"{checksum}.json"

    def _payload(self,kind,payload):
        try:
            normalized=plain(decode_record(kind,plain(payload)))
            _safe(normalized)
            return normalized
        except ArtifactError:
            raise
        except (ValueError,TypeError,KeyError,OverflowError) as error:
            raise ArtifactError("Invalid typed artifact payload") from error

    def put(self,kind:ArtifactKind,payload) -> ArtifactRef:
        self._writable()
        if kind not in ArtifactKind.__args__:
            raise ArtifactError("Unknown artifact kind")
        normalized=self._payload(kind,payload)
        if kind=="metrics":
            self._verify_metric_sources(decode_record(kind,normalized))
        data=canonical({"schema_version":1,"kind":kind,"payload":normalized})
        ref=ArtifactRef(kind,_sha(data),len(data))
        _publish(self._artifact_path(kind,ref.digest,create=True),data)
        return ref

    def _load(self,ref:ArtifactRef):
        if not isinstance(ref,ArtifactRef):
            raise ArtifactError("Expected immutable ArtifactRef")
        data=_read_bytes(self._artifact_path(ref.kind,ref.digest))
        if len(data)!=ref.size_bytes or _sha(data)!=ref.digest:
            raise ArtifactError("Artifact checksum or size mismatch")
        envelope=_json(data)
        if (not isinstance(envelope,dict) or set(envelope)!={"schema_version","kind","payload"}
                or type(envelope["schema_version"]) is not int or envelope["schema_version"]!=ref.schema_version
                or envelope["kind"]!=ref.kind
                or canonical(envelope)!=data):
            raise ArtifactError("Artifact envelope/version mismatch")
        payload=self._payload(ref.kind,envelope["payload"])
        # Metric evidence predating explicit policy fields remains readable
        # as explicitly unknown policy; do not rewrite its immutable digest.
        if ref.kind=="metrics" and "policy" not in envelope["payload"] and "policy_sha256" not in envelope["payload"]:
            payload={key:value for key,value in payload.items() if key not in ("policy","policy_sha256")}
        if canonical(payload)!=canonical(envelope["payload"]):
            raise ArtifactError("Artifact payload is not canonical typed evidence")
        if ref.kind=="metrics":
            self._verify_metric_sources(decode_record(ref.kind,payload))
        return payload

    def resolve(self,kind:ArtifactKind,checksum:str) -> ArtifactRef:
        data=_read_bytes(self._artifact_path(kind,checksum))
        ref=ArtifactRef(kind,checksum,len(data))
        self._load(ref)
        return ref

    def read(self,ref:ArtifactRef):
        """Return a detached, verified canonical JSON value."""
        return self._load(ref)

    def read_record(self,ref:ArtifactRef):
        """Decode reviewed typed evidence, never a caller-selected codec."""
        return decode_record(ref.kind,self.read(ref))

    def artifact_value(self,ref:ArtifactRef) -> ArtifactValue:
        return ArtifactValue(ref.kind,ref.digest,self.read(ref))

    def put_value(self,artifact:ArtifactValue) -> ArtifactRef:
        """Persist an executor handle only if payload exactly hashes to its identity."""
        normalized=self._payload(artifact.kind,artifact.value)
        candidate=canonical({"schema_version":1,"kind":artifact.kind,"payload":normalized})
        if _sha(candidate)!=artifact.digest:
            raise ArtifactError("Executor artifact digest disagrees with stored content")
        return self.put(artifact.kind,normalized)

    def _verify_metric_sources(self,evidence:MetricEvidence):
        sources={ref.kind:self.read_record(ref) for ref in evidence.sources}
        if evidence.evidence_kind=="forecast":
            pred=sources["predictions"]
            labels=sources["settled_labels"]
            if pred.task!=evidence.task or labels.task!=evidence.task:
                raise ArtifactError("Metric task differs from stored source evidence")
            if evidence.policy is not None:
                try:
                    cutoff=utc(evidence.policy["as_of"])
                except (KeyError,TypeError,ValueError) as error:
                    raise ArtifactError("Frozen forecast policy requires explicit evaluation cutoff") from error
                if cutoff!=labels.as_of:
                    raise ArtifactError("Frozen metric policy differs from label settlement cutoff")
            key=lambda r:(r.asset,r.origin_at,r.target_end)
            predictions={key(r):r for r in pred.records}
            actual={key(r) for r in labels.records}
            if {key(r) for r in evidence.cohort}!=set(predictions):
                raise ArtifactError("Metric cohort differs from expected forecast roster")
            for row in evidence.cohort:
                index=key(row)
                predicted=predictions[index]
                if row.status=="ok" and (predicted.status!="ok" or index not in actual):
                    raise ArtifactError("Scored cohort has failed, missing or unsettled evidence")
                if predicted.status!="ok" and row.status!=predicted.status:
                    raise ArtifactError("Metric cohort failed/pending prediction status mismatch")
                if predicted.status=="ok" and index not in actual and row.status not in ("pending","skipped"):
                    raise ArtifactError("Unsettled metric cohort status mismatch")
        else:
            equity=sources["equity_ledger"]
            if equity.calendar!=evidence.calendar or equity.currency!=evidence.currency:
                raise ArtifactError("Portfolio metric calendar/currency mismatch")
            observed={(equity.asset,left.at,right.at) for left,right in zip(equity.records,equity.records[1:])}
            scored={(r.asset,r.origin_at,r.target_end) for r in evidence.cohort if r.status=="ok"}
            if not scored<=observed:
                raise ArtifactError("Scored portfolio cohort missing equity marks")
            if all(r.status=="ok" for r in evidence.cohort) and scored!=observed:
                raise ArtifactError("Complete portfolio cohort differs from saved equity periods")

    def _run_folder(self,run_id:str,*,create=False) -> Path:
        if not digest(run_id):
            raise ArtifactError("Run ID must be lowercase SHA-256")
        folder=self.runs/run_id
        if self.runs.is_symlink() or folder.is_symlink():
            raise ArtifactError("Run directory cannot be a symbolic link")
        if create:
            self._writable()
            _mkdir(folder)
        return folder

    @staticmethod
    def _expected_kinds(plan:ExecutionPlan):
        kinds={}
        for stage in plan.stages:
            if stage.kind=="bind-data":
                kinds[f"dataset:{stage.id}"]="dataset_binding"
            for binding in stage.inputs:
                if binding.digest_key is not None:
                    kinds[binding.digest_key]=binding.port.kind
        return kinds

    def publish_run(self,plan:ExecutionPlan,record:RunRecord) -> RunManifest:
        """Publish only after handlers store verified output and input content.

        No implicit conversion of opaque in-memory model/provider state. An
        executor handle may contain trusted runtime objects while its digest
        refers to separately materialized safe evidence.
        """
        if not isinstance(plan,ExecutionPlan) or not isinstance(record,RunRecord):
            raise ArtifactError("Expected execution plan and terminal record")
        if (record.plan_sha256!=plan.fingerprint()
                or record.run_id!=plan.idempotency_key(dict(record.input_digests),code_sha256=record.code_sha256)):
            raise ArtifactError("Executor record identity does not match plan and inputs")
        kinds=self._expected_kinds(plan)
        inputs=tuple((key,self.resolve(kinds[key],checksum)) for key,checksum in record.input_digests)
        outputs=[]
        for attempt in record.attempts:
            for stage in attempt.stages:
                for ref in stage.outputs:
                    outputs.append(StoredOutput(attempt.number,stage.stage_id,ref.port,
                                                self.resolve(ref.kind,ref.digest)))
        self._verify_graph(record,plan.to_dict(),inputs,outputs)
        datasets,cutoffs=self._provenance(inputs,outputs)
        self._verify_checkpoint_provenance(record,plan.to_dict(),outputs,inputs)
        manifest=RunManifest(record,plan.canonical_json(),plan.spec.fingerprint(),inputs,tuple(outputs),
                             datasets,cutoffs)
        payload=plain(manifest)
        _safe(payload)
        envelope={"payload":payload,"sha256":_sha(canonical(payload))}
        folder=self._run_folder(record.run_id,create=True)
        # Earlier published attempts remain immutable; a later terminal
        # snapshot cannot rewrite their history or change the input identity.
        for path in folder.iterdir():
            if _NAME.fullmatch(path.name) and int(path.stem)<manifest.attempt:
                earlier=self.read_manifest(record.run_id,int(path.stem))
                if (earlier.record.attempts != record.attempts[:earlier.attempt]
                        or earlier.inputs!=manifest.inputs):
                    raise ArtifactError("New manifest conflicts with prior immutable attempt history")
        _publish(folder/f"{manifest.attempt}.json",canonical(envelope))
        return manifest

    def _provenance(self,inputs,outputs):
        datasets=[]
        for key,ref in inputs:
            if ref.kind=="dataset_binding":
                binding=self.read_record(ref)
                if any(item.input_key!=key for item in binding.snapshots):
                    raise ArtifactError("Dataset binding provenance key mismatch")
                datasets.extend(binding.snapshots)
        cutoffs=[]
        for output in outputs:
            if output.artifact.kind=="checkpoint":
                record=self.read_record(output.artifact)
                cutoffs.append((output.attempt,output.stage_id,record.fit_cutoff.isoformat().replace("+00:00","Z")))
        return tuple(datasets),tuple(sorted(cutoffs))

    @staticmethod
    def _stages_from_plan(plan):
        """Parse named typed ports from the exact saved canonical plan."""
        result=[]
        try:
            for raw in plan["stages"]:
                stage=Stage(raw["id"],raw["scope"],raw["kind"],
                    tuple(StageInput(ArtifactPort(**entry["port"]),entry["producer"],
                                     entry["output"],entry["external_ref"]) for entry in raw["inputs"]),
                    tuple(ArtifactPort(**entry) for entry in raw["outputs"]),
                    tuple(ComponentRef(**entry) for entry in raw["plugins"]))
                if list(stage.dependencies)!=raw["dependencies"]:
                    raise ArtifactError("Saved stage dependency roster mismatch")
                result.append(stage)
            validate_graph(tuple(result))
        except ArtifactError:
            raise
        except (TypeError,ValueError,KeyError) as error:
            raise ArtifactError("Invalid saved typed stage graph") from error
        return tuple(result)

    @staticmethod
    def _leaf_specs(plan):
        root=ResearchSpec.from_dict(plan["spec"])
        specs={"root":root}
        if root.kind in ("benchmark","hypothesis"):
            group=root.plan.benchmark if root.kind=="hypothesis" else root.plan
            specs.update({f"arm-{i:03d}":spec for i,spec in enumerate(group.experiments)})
        return specs

    @staticmethod
    def _task_matches(identity,task,spec):
        return (identity.id,identity.version,canonical(identity.parameters),identity.horizon,
                identity.horizon_unit,identity.calendar,identity.price_field)==(
                task.component.id,task.component.version,canonical(task.component.parameters),
                task.horizon,task.horizon_unit,spec.calendar,task.price_field)

    def _verify_graph(self,record,plan,inputs,outputs):
        """Bind persisted result identities and source evidence to the exact DAG.

        Every attempt is an ordered stage prefix; successful attempts are full.
        Produced inputs refer only to an earlier success in the same attempt.
        A stage cannot substitute unrelated, otherwise valid stored evidence.
        """
        stages=self._stages_from_plan(plan)
        stage_ids=tuple(stage.id for stage in stages)
        specs=self._leaf_specs(plan)
        expected_inputs={}
        for stage in stages:
            if stage.kind=="bind-data":
                expected_inputs[f"dataset:{stage.id}"]="dataset_binding"
            for binding in stage.inputs:
                if binding.digest_key is not None:
                    expected_inputs[binding.digest_key]=binding.port.kind
        input_map=dict(inputs)
        if (len(input_map)!=len(inputs) or set(input_map)!=set(expected_inputs)
                or any(ref.kind!=expected_inputs[key] for key,ref in input_map.items())):
            raise ArtifactError("Run artifact input bindings differ from typed plan")
        by_output={(item.attempt,item.stage_id,item.port):item.artifact for item in outputs}
        for attempt in record.attempts:
            attempt_ids=tuple(stage.stage_id for stage in attempt.stages)
            if (attempt_ids!=stage_ids[:len(attempt_ids)]
                    or (attempt.status=="succeeded" and attempt_ids!=stage_ids)):
                raise ArtifactError("Executor stages are not the exact plan prefix/full workflow")
            produced={}
            for stage,observed in zip(stages,attempt.stages):
                if observed.status!="succeeded":
                    continue
                refs={ref.port:(ref.kind,ref.digest) for ref in observed.outputs}
                declared={port.name:port.kind for port in stage.outputs}
                if set(refs)!=set(declared) or any(refs[name][0]!=kind for name,kind in declared.items()):
                    raise ArtifactError("Executor output ports/kinds differ from typed plan")
                resolved={}
                for binding in stage.inputs:
                    if binding.external_ref is not None:
                        artifact=input_map[binding.digest_key]
                    else:
                        artifact=produced.get((binding.producer,binding.output))
                        if artifact is None:
                            raise ArtifactError("Missing same-attempt stage dependency evidence")
                    if artifact.kind!=binding.port.kind:
                        raise ArtifactError("Resolved stage input kind mismatch")
                    resolved[binding.port.name]=artifact
                for name in declared:
                    artifact=by_output.get((attempt.number,stage.id,name))
                    if artifact is None or (artifact.kind,artifact.digest)!=refs[name]:
                        raise ArtifactError("Stored stage output differs from executor evidence")
                    produced[stage.id,name]=artifact
                    if stage.kind=="bind-data":
                        key=f"dataset:{stage.id}"
                        if artifact!=input_map[key]:
                            raise ArtifactError("Dataset stage output differs from resolved binding")
                    if artifact.kind=="metrics":
                        evidence=self.read_record(artifact)
                        if set(evidence.sources)!=set(resolved.values()):
                            raise ArtifactError("Metric source digests differ from resolved graph inputs")
                        leaf=specs[stage.scope]
                        task=getattr(leaf.plan,"task",None)
                        if task is not None and (evidence.task is None or not self._task_matches(evidence.task,task,leaf)):
                            raise ArtifactError("Metric task identity differs from plan")
                        if evidence.calendar!=leaf.calendar or (
                                hasattr(leaf.plan,"currency") and evidence.currency!=leaf.plan.currency):
                            raise ArtifactError("Metric calendar/currency differs from plan")
                    if artifact.kind=="predictions":
                        evidence=self.read_record(artifact)
                        leaf=specs[stage.scope]
                        task=leaf.plan.task
                        model=leaf.plan.model
                        checkpoint=resolved.get("checkpoint")
                        if ((evidence.model_id,evidence.model_version)!=(model.id,model.version)
                                or not self._task_matches(evidence.task,task,leaf)
                                or evidence.checkpoint_digest!=(checkpoint.digest if checkpoint else None)):
                            raise ArtifactError("Prediction task/model/checkpoint differs from plan")
                        if checkpoint is not None and evidence.fit_cutoff!=self.read_record(checkpoint).fit_cutoff:
                            raise ArtifactError("Prediction fit cutoff differs from input checkpoint")
                        data=self.read_record(input_map[f"dataset:{stage.scope}.bind-data"])
                        if not set(evidence.snapshot_digests)<={item.snapshot_sha256 for item in data.snapshots}:
                            raise ArtifactError("Prediction snapshot identities differ from bound dataset evidence")
        for stage in stages:
            if stage.kind!="bind-data":
                continue
            key=f"dataset:{stage.id}"
            binding=self.read_record(input_map[key])
            leaf=specs[stage.scope]
            dataset=leaf.plan.data.dataset
            for item in binding.snapshots:
                if (item.input_key!=key or (item.provider_id,item.provider_version)!=(dataset.id,dataset.version)
                        or item.calendar!=leaf.calendar or item.as_of>leaf.as_of):
                    raise ArtifactError("Dataset provenance differs from declared binding")

    def _verify_checkpoint_provenance(self,record,plan,outputs,inputs):
        specs=self._leaf_specs(plan)
        scopes={stage["id"]:stage["scope"] for stage in plan["stages"]}
        input_refs=dict(inputs)
        for output in outputs:
            if output.artifact.kind!="checkpoint":
                continue
            checkpoint=self.read_record(output.artifact)
            scope=scopes.get(output.stage_id)
            if (scope not in specs or checkpoint.plan_sha256!=record.plan_sha256
                    or checkpoint.code_sha256!=record.code_sha256
                    or checkpoint.spec_sha256!=specs[scope].fingerprint()):
                raise ArtifactError("Checkpoint provenance disagrees with executing run/leaf spec")
            leaf=specs[scope]
            model=leaf.plan.model
            if ((checkpoint.model_id,checkpoint.model_version,canonical(checkpoint.model_parameters))!=(
                    model.id,model.version,canonical(model.parameters))
                    or not self._task_matches(checkpoint.task,leaf.plan.task,leaf)
                    or not leaf.plan.data.interval.start<checkpoint.fit_cutoff<=leaf.as_of):
                raise ArtifactError("Checkpoint model/task/fit-cutoff differs from leaf plan")
            binding=self.read_record(input_refs[f"dataset:{scope}.bind-data"])
            if not set(checkpoint.snapshot_digests)<={snapshot.snapshot_sha256 for snapshot in binding.snapshots}:
                raise ArtifactError("Checkpoint snapshot identities differ from bound dataset evidence")

    def read_manifest(self,run_id:str,attempt:int|None=None) -> RunManifest:
        folder=self._run_folder(run_id)
        if not folder.is_dir():
            raise ArtifactError("Unknown run manifest")
        if attempt is None:
            attempts=[int(path.stem) for path in folder.iterdir() if _NAME.fullmatch(path.name)]
            if not attempts:
                raise ArtifactError("Unknown run manifest")
            attempt=max(attempts)
        if type(attempt) is not int or attempt<1:
            raise ArtifactError("Invalid run attempt")
        data=_read_bytes(folder/f"{attempt}.json")
        envelope=_json(data)
        if (not isinstance(envelope,dict) or set(envelope)!={"payload","sha256"}
                or _sha(canonical(envelope["payload"]))!=envelope["sha256"] or canonical(envelope)!=data):
            raise ArtifactError("Run manifest checksum mismatch")
        _safe(envelope["payload"])
        try:
            manifest=RunManifest.from_dict(envelope["payload"])
        except (TypeError,ValueError,KeyError) as error:
            raise ArtifactError("Invalid run manifest records") from error
        if manifest.run_id!=run_id or manifest.attempt!=attempt:
            raise ArtifactError("Run manifest file identity mismatch")
        for _,ref in manifest.inputs:
            self.read(ref)
        for output in manifest.outputs:
            self.read(output.artifact)
        plan=_json(manifest.plan_json.encode())
        self._verify_graph(manifest.record,plan,manifest.inputs,manifest.outputs)
        self._verify_checkpoint_provenance(manifest.record,plan,manifest.outputs,manifest.inputs)
        if self._provenance(manifest.inputs,manifest.outputs)!=(manifest.datasets,manifest.fit_cutoffs):
            raise ArtifactError("Manifest provenance disagrees with verified stored evidence")
        return manifest

    def rebuild_index(self) -> tuple[RunIndexEntry,...]:
        """Rebuild latest-run index from verified manifests, no execution/cache."""
        results=[]
        if self.runs.is_symlink():
            raise ArtifactError("Run directory cannot be a symbolic link")
        for folder in sorted(self.runs.iterdir()):
            if not digest(folder.name):
                continue
            if not folder.is_dir() or folder.is_symlink():
                raise ArtifactError("Invalid run manifest directory")
            attempts=sorted(int(path.stem) for path in folder.iterdir() if _NAME.fullmatch(path.name))
            if not attempts:
                continue
            manifests=[self.read_manifest(folder.name,attempt) for attempt in attempts]
            current=manifests[-1]
            if any(old.record.attempts!=current.record.attempts[:old.attempt]
                   or old.inputs!=current.inputs for old in manifests[:-1]):
                raise ArtifactError("Run manifest history conflict")
            data=_read_bytes(folder/f"{current.attempt}.json")
            results.append(RunIndexEntry(current.run_id,current.attempt,current.status,current.spec_sha256,
                                         current.record.plan_sha256,current.record.code_sha256,_sha(data)))
        return tuple(results)
