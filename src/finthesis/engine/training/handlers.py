"""Trusted local training/inference stage adapters and durable artifact bridges.

No descriptor entry point is imported dynamically. The caller selects an
explicit trusted component resolver and codecs. The reference resolver below
supports the reviewed tabular components; other reviewed resolvers can be
supplied without changing the engine.
"""

from hashlib import sha256
from typing import Callable, Mapping

from ...components.features import EMA, MACD, RSI, SMA, LaggedReturn, VolumeSMA
from ...components.models.baselines import HistoricalMean, Persistence
from ...components.models.chronos import Chronos2LoRA, Chronos2LoRACodec, Chronos2ZeroShot
from ...components.models.random_forest import RandomForest
from ...components.models.optional.chronos_bolt import ChronosBoltTiny
from ...components.tasks.direction import DirectionUpTask
from ...components.tasks.returns import LogReturnTask, QuantileLogReturnTask
from ...core.contracts import Feature, FeatureBatch, InferenceContext, Observation, Task, TaskDefinition, TaskRequest
from ...core.research_spec import BenchmarkPlan, ComponentRef, HypothesisPlan, InferPlan, TaskPlan, TrainPlan
from ...core.catalog import builtin_registry
from ...core.registry import Registry
from ..artifacts.records import (
    ArtifactRef, CheckpointRecord, DatasetBindingEvidence, DatasetProvenance, LabelEvidence,
    LabelRecord, PredictionEvidence, PredictionRecord, TaskIdentity, canonical,
)
from ..artifacts.store import ArtifactStore
from ..inference.predict import check_inference_request, predict_origins
from ..runtime.executor import ArtifactValue, StageContext
from ..runtime.planner import ExecutionPlan, Stage
from .checkpoints import Checkpoint, CheckpointCodec, HistoricalMeanCodec, fit_checkpoint
from .materialize import (BoundForecastData, canonical_json, fingerprint, is_digest, materialize_origins,
                          materialize_sequence_origins, plain, settled_labels)
from .splits import StandardizationState

# Explicit reviewed reference dispatch; never use registry entry_point strings.
_REFERENCE = {
    "technical/sma": SMA, "technical/ema": EMA, "technical/macd": MACD,
    "technical/rsi": RSI, "technical/lagged-return": LaggedReturn, "technical/volume-sma": VolumeSMA,
    "finthesis/log-return": LogReturnTask, "finthesis/log-return-quantiles": QuantileLogReturnTask,
    "finthesis/direction-up": DirectionUpTask,
    "finthesis/persistence": Persistence, "finthesis/historical-mean": HistoricalMean,
    "finthesis/random-forest": RandomForest,
    "finthesis/chronos2-zero-shot": Chronos2ZeroShot, "finthesis/chronos2-lora": Chronos2LoRA,
    "finthesis/chronos-bolt-tiny": ChronosBoltTiny,
}


def reference_component(ref: ComponentRef) -> object:
    if ref.id not in _REFERENCE or ref.version != "0.1.0":
        raise ValueError(f"No trusted reference implementation for {ref.id}@{ref.version}")
    return _REFERENCE[ref.id](**dict(ref.parameters))


def _task_identity(task: TaskPlan, definition: TaskDefinition) -> TaskIdentity:
    return TaskIdentity(task.component.id, task.component.version, task.horizon, task.horizon_unit,
                        definition.request.calendar, definition.output_kind, task.price_field,
                        task.component.parameters)


def _task_from_identity(identity: TaskIdentity) -> tuple[TaskPlan, TaskDefinition]:
    task = TaskPlan(ComponentRef("task", identity.id, identity.version, identity.parameters),
                    identity.horizon, identity.horizon_unit, identity.price_field)
    definition = TaskDefinition(TaskRequest(identity.id, identity.horizon, identity.horizon_unit, identity.calendar),
                                identity.output_kind)
    return task, definition


def _leaf(plan: ExecutionPlan, scope: str):
    if scope == "root":
        return plan.spec
    group = plan.spec.plan
    if isinstance(group, HypothesisPlan):
        group = group.benchmark
    if not isinstance(group, BenchmarkPlan):
        raise ValueError("Unknown forecast leaf scope")
    return group.experiments[int(scope.removeprefix("arm-"))]


def _provenance(bound: BoundForecastData, input_key: str) -> tuple[DatasetProvenance, ...]:
    snapshots = tuple(item.snapshot for item in bound.origins + bound.label_snapshots)
    rows = {}
    for snapshot in snapshots:
        metadata = snapshot.metadata
        request_hash = fingerprint(snapshot.request)
        record = DatasetProvenance(
            input_key, bound.data.dataset.id, bound.data.dataset.version,
            request_hash, metadata.snapshot_sha256, metadata.source_sha256,
            metadata.source_revision, metadata.license, metadata.calendar, snapshot.request.as_of,
        )
        actual = fingerprint(snapshot)
        if request_hash in rows and rows[request_hash] != (record, actual):
            raise ValueError("Repeated as-of snapshot request produced different evidence")
        rows[request_hash] = (record, actual)
    return tuple(rows[key][0] for key in sorted(rows))


def persist_forecast_binding(store: ArtifactStore, bound: BoundForecastData, input_key: str) -> ArtifactRef:
    """Persist actual frozen snapshots/policy, not a mutable provider or path."""
    payload = bound.to_payload()
    identity = sha256(canonical(payload)).hexdigest()
    if identity != bound.fingerprint():
        raise ValueError("Canonical bound forecast identity mismatch")
    return store.put("dataset_binding", DatasetBindingEvidence(_provenance(bound, input_key), identity, payload))


def read_forecast_binding(store: ArtifactStore, ref: ArtifactRef, input_key: str) -> BoundForecastData:
    if ref.kind != "dataset_binding":
        raise ValueError("Expected dataset binding")
    evidence = store.read_record(ref)
    if not isinstance(evidence, DatasetBindingEvidence) or evidence.binding_payload is None:
        raise ValueError("Forecast binding requires actual frozen snapshot payload")
    bound = BoundForecastData.from_payload(evidence.binding_payload)
    if bound.fingerprint() != evidence.binding_sha256 or _provenance(bound, input_key) != evidence.snapshots:
        raise ValueError("Forecast binding payload disagrees with provenance")
    return bound


def _check_bound(bound: BoundForecastData, spec) -> None:
    plan = spec.plan
    if not isinstance(plan, (TrainPlan, InferPlan)):
        raise ValueError("Expected train or infer workflow")
    if (canonical_json(bound.data) != canonical_json(plan.data)
            or canonical_json(bound.task) != canonical_json(plan.task)
            or bound.as_of != spec.as_of or bound.policy.calendar != spec.calendar
            or (bound.policy.split is not None) != isinstance(plan, TrainPlan)):
        raise ValueError("Resolved forecast binding differs from validated leaf spec")
    if isinstance(plan, InferPlan) and plan.mode != "offline":
        raise ValueError("This reference runtime supports offline/historical inference only")


def _context_from_payload(raw: Mapping) -> InferenceContext:
    if set(raw) != {"origin_at", "task", "features", "target_ends"}:
        raise ValueError("Invalid label-free origin context payload")
    from ..artifacts.records import utc

    task = raw["task"]
    defined = TaskDefinition(TaskRequest(**task["request"]), task["output_kind"])
    rows = tuple(Observation(row["asset"], utc(row["observed_at"]), utc(row["available_at"]), row["values"])
                 for row in raw["features"]["rows"])
    return InferenceContext(utc(raw["origin_at"]), defined, FeatureBatch(rows),
                            {asset: utc(end) for asset, end in raw["target_ends"].items()})


def _checkpoint_record(checkpoint: Checkpoint, snapshots: tuple[str, ...]) -> CheckpointRecord:
    return CheckpointRecord(
        checkpoint.codec_id, str(checkpoint.codec_version), checkpoint.model.id, checkpoint.model.version,
        checkpoint.model.parameters, _task_identity(checkpoint.task, checkpoint.definition),
        checkpoint.fit_cutoff, checkpoint.training_sha256, snapshots,
        checkpoint.spec_sha256, checkpoint.plan_sha256, checkpoint.code_sha256,
        {"model_state": checkpoint.state, "dataset_sha256": checkpoint.dataset_sha256,
         "training_count": checkpoint.training_count, "feature_recipe_sha256": checkpoint.feature_recipe_sha256},
        plain(checkpoint.transform_state) if checkpoint.transform_state is not None else None,
    )


def _restore_record(record: CheckpointRecord) -> Checkpoint:
    if set(record.state) != {"model_state", "dataset_sha256", "training_count", "feature_recipe_sha256"}:
        raise ValueError("Unsupported checkpoint state envelope")
    task, definition = _task_from_identity(record.task)
    transform = StandardizationState(**record.transform_state) if record.transform_state is not None else None
    if (not record.codec_version.isascii() or not record.codec_version.isdecimal()
            or str(int(record.codec_version)) != record.codec_version):
        raise ValueError("Unsupported checkpoint codec version representation")
    return Checkpoint(
        ComponentRef("model", record.model_id, record.model_version, record.model_parameters),
        task, definition, record.fit_cutoff, record.codec_id, int(record.codec_version),
        record.state["model_state"], record.state["dataset_sha256"], record.training_cohort_sha256, record.state["feature_recipe_sha256"],
        record.spec_sha256, record.plan_sha256, record.code_sha256, record.state["training_count"], transform,
    )


def _training_snapshot_digests(bound: BoundForecastData, labels) -> tuple[str, ...]:
    cutoff = bound.policy.split.train.end
    keys = {(label.origin_at, label.target_end) for label in labels
            if bound.policy.split.train.contains(label.origin_at) and label.target_end < cutoff
            and label.settled_at <= cutoff}
    digests = {item.snapshot.metadata.snapshot_sha256 for item in bound.origins
               if (item.origin.decision_at, item.target_end) in keys}
    digests.update(item.snapshot.metadata.snapshot_sha256 for item in bound.label_snapshots if item.phase == "train")
    return tuple(sorted(digests))


class ForecastHandlers:
    """Trusted stage dispatch for supervised train and offline infer leaves."""

    def __init__(self, store: ArtifactStore, *, code_sha256: str,
                 resolve_component: Callable[[ComponentRef], object] = reference_component,
                 codecs: Mapping[tuple[str, str], CheckpointCodec] | None = None,
                 registry: Registry | None = None):
        if not isinstance(store, ArtifactStore) or not is_digest(code_sha256) or not callable(resolve_component):
            raise ValueError("Explicit artifact store, code SHA-256 and trusted resolver required")
        self.store = store
        self.code_sha256 = code_sha256
        self.resolve_component = resolve_component
        self.registry = registry if registry is not None else builtin_registry()
        self.codecs = dict(codecs) if codecs is not None else {
            ("finthesis/historical-mean", "0.1.0"): HistoricalMeanCodec(),
            ("finthesis/chronos2-lora", "0.1.0"): Chronos2LoRACodec(),
        }

    def handlers(self) -> dict[str, Callable]:
        return {
            "bind-data": self.bind_data, "prepare-features": self.features,
            "settle-labels": self.labels, "fit-model": self.fit,
            "inference-context": self.features, "predict": self.predict,
        }

    def _read(self, value: ArtifactValue):
        return self.store.read_record(self.store.resolve(value.kind, value.digest))

    def _output(self, kind, payload):
        return {"result": self.store.artifact_value(self.store.put(kind, payload))}

    def _bound(self, value: ArtifactValue, context: StageContext) -> BoundForecastData:
        key = f"dataset:{context.stage.scope}.bind-data"
        if value.kind != "dataset_binding" or value.digest != context.dataset_binding_digest:
            raise ValueError("Forecast binding differs from exact resolved dataset input")
        bound = read_forecast_binding(self.store, self.store.resolve(value.kind, value.digest), key)
        _check_bound(bound, _leaf(context.plan, context.stage.scope))
        task = self.resolve_component(bound.task.component)
        if not isinstance(task, Task) or task.define(bound.definition.request) != bound.definition:
            raise ValueError("Bound task definition differs from trusted task adapter")
        return bound

    def bind_data(self, stage: Stage, inputs, context: StageContext):
        if context.resolved_dataset is None:
            raise ValueError("Resolved dataset binding required")
        self._bound(context.resolved_dataset, context)
        return {"result": context.resolved_dataset}

    def features(self, stage: Stage, inputs, context: StageContext):
        bound = self._bound(inputs["dataset"], context)
        refs = tuple(ref for ref in stage.plugins if ref.kind == "feature")
        plugins = tuple(self.resolve_component(ref) for ref in refs)
        for ref, plugin in zip(refs, plugins):
            manifest = getattr(plugin, "manifest", None)
            if (not isinstance(plugin, Feature) or manifest is None
                    or (manifest.family, manifest.id, manifest.version) != (ref.kind, ref.id, ref.version)):
                raise ValueError("Trusted resolver returned incompatible feature")
            for key, value in ref.parameters.items():
                if not hasattr(plugin, key) or canonical_json(getattr(plugin, key)) != canonical_json(value):
                    raise ValueError(f"Trusted feature parameter differs: {key}")
        spec = _leaf(context.plan, stage.scope)
        ref = spec.plan.model
        descriptor = self.registry.lookup(ref.id, family="model", version=ref.version)
        sequence = "sequence-context" in descriptor.manifest.capabilities
        if sequence:
            context.plan.verify_registry(self.registry)
            if ref.parameters.get("price_field", "close") != bound.task.price_field:
                raise ValueError("Sequence model price field differs from task target")
            if bound.policy.standardize_fields:
                raise ValueError("Sequence return model cannot standardize raw price input")
        rows = (materialize_sequence_origins(bound, plugins) if sequence and isinstance(spec.plan, InferPlan)
                else materialize_origins(bound, plugins))
        return self._output(stage.outputs[0].kind, {"binding_digest": inputs["dataset"].digest, "contexts": plain(rows)})

    def labels(self, stage: Stage, inputs, context: StageContext):
        bound = self._bound(inputs["dataset"], context)
        task = self.resolve_component(bound.task.component)
        labels = settled_labels(bound, task)
        return self._output("settled_labels", LabelEvidence(
            _task_identity(bound.task, bound.definition), bound.as_of,
            tuple(LabelRecord(row.asset, row.origin_at, row.target_end, row.settled_at, row.value) for row in labels),
        ))

    def _vectors(self, value: ArtifactValue, context: StageContext):
        payload = self._read(value)
        if not isinstance(payload, Mapping) or set(payload) != {"binding_digest", "contexts"}:
            raise ValueError("Invalid persisted point-in-time context batch")
        binding = self.store.resolve("dataset_binding", payload["binding_digest"])
        bound = self._bound(self.store.artifact_value(binding), context)
        contexts = tuple(_context_from_payload(item) for item in payload["contexts"])
        expected = {(asset, item.origin.decision_at, item.target_end) for item in bound.origins for asset in bound.data.assets}
        actual = [(asset, row.origin_at, end) for row in contexts for asset, end in row.target_ends.items()]
        if (len(actual) != len(expected) or set(actual) != expected or any(row.task != bound.definition for row in contexts)):
            raise ValueError("Persisted context batch differs from bound forecast origins")
        return bound, contexts

    def fit(self, stage: Stage, inputs, context: StageContext):
        bound, contexts = self._vectors(inputs["features"], context)
        evidence = self._read(inputs["labels"])
        label_task = self.resolve_component(bound.task.component)
        labels = settled_labels(bound, label_task)
        expected = LabelEvidence(_task_identity(bound.task, bound.definition), bound.as_of,
                                 tuple(LabelRecord(row.asset, row.origin_at, row.target_end, row.settled_at, row.value)
                                       for row in labels))
        if evidence != expected:
            raise ValueError("Label artifact differs from frozen phase evidence")
        spec = _leaf(context.plan, stage.scope)
        model_ref = spec.plan.model
        codec = self.codecs.get((model_ref.id, model_ref.version))
        model = self.resolve_component(model_ref)
        if context.code_sha256 != self.code_sha256:
            raise ValueError("Trusted handler code identity differs from executor")
        checkpoint = fit_checkpoint(
            bound, contexts, labels, model, model_ref, codec,
            spec_sha256=spec.fingerprint(), plan_sha256=context.plan.fingerprint(),
            code_sha256=context.code_sha256,
        )
        return self._output("checkpoint", _checkpoint_record(checkpoint, _training_snapshot_digests(bound, labels)))

    def predict(self, stage: Stage, inputs, context: StageContext):
        bound, contexts = self._vectors(inputs["context"], context)
        spec = _leaf(context.plan, stage.scope)
        model_ref = spec.plan.model
        model = self.resolve_component(model_ref)
        checkpoint_ref = inputs.get("checkpoint")
        checkpoint = _restore_record(self._read(checkpoint_ref)) if checkpoint_ref is not None else None
        codec = self.codecs.get((model_ref.id, model_ref.version))
        if checkpoint is not None and "sequence-context" in model.manifest.capabilities and checkpoint.transform_state is not None:
            raise ValueError("Sequence checkpoint cannot restore a raw-price standardization transform")
        contexts = check_inference_request(model, model_ref, bound.task, contexts,
                                           checkpoint=checkpoint, codec=codec, feature_refs=bound.data.features)
        records = []
        for origin in contexts:
            context.check()  # Cancellation/timeout is not a prediction failure.
            try:
                result = predict_origins(model, model_ref, bound.task, (origin,),
                                         checkpoint=checkpoint, codec=codec, feature_refs=bound.data.features)
            except Exception as error:
                # Keep the exact requested cohort, without exposing potentially
                # private exception text or inventing a value.
                records.extend(PredictionRecord(asset, origin.origin_at, end, status="failed",
                                                reason=f"Model prediction failed ({type(error).__name__})")
                               for asset, end in sorted(origin.target_ends.items()))
            else:
                records.extend(PredictionRecord(row.asset, row.origin_at, row.target_end, value=row.value,
                                                quantiles=tuple(row.quantiles.items())) for row in result.rows)
        evidence = PredictionEvidence(
            _task_identity(bound.task, bound.definition), model_ref.id, model_ref.version,
            tuple(records),
            checkpoint.fit_cutoff if checkpoint is not None else None,
            checkpoint_ref.digest if checkpoint_ref is not None else None,
            tuple(sorted({item.snapshot.metadata.snapshot_sha256 for item in bound.origins})),
        )
        return self._output("predictions", evidence)
