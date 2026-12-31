"""Public local Finthesis facade.

Stable imports: ResearchClient, SDKError, ResearchSpec, ComponentRef, DataPlan,
TaskPlan, BacktestPolicy, EvaluationPolicy, ArtifactRef, RunSelection.
Components implement protocols in finthesis.core.contracts and are explicitly
registered via finthesis.core.registry. No LLM, network service, or optional
ML package is required for this facade.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..core.catalog import builtin_registry
from ..core.registry import Registry
from ..core.research_spec import (ResearchSpec, ComponentRef, DataPlan, TaskPlan, TimeRange, Budget,
                                 BacktestPlan, TrainPlan, InferPlan, EvaluatePlan, BenchmarkPlan, HypothesisPlan)
from ..core.validation import ValidationPolicy, validate
from ..engine.artifacts.records import ArtifactRef, plain as to_jsonable
from ..engine.artifacts.store import ArtifactStore, RunManifest, ArtifactError
from ..engine.backtest.handlers import leaf_spec, persist_replay_binding, resolve_replay_snapshots
from ..engine.evaluation.comparison import RunSelection, compare_runs, render_svg
from ..engine.evaluation.independent import EvaluationPolicy, evaluation_runtime_sha256
from ..engine.evaluation.hypothesis import ExecutionBinding, RunLink, freeze_protocol, persist_hypothesis_result
from ..core.hypothesis import ArmRole
from ..engine.runtime.executor import LocalExecutor, LocalRunStore, RunRecord, ExecutionError
from ..engine.runtime.planner import BacktestPolicy, ExecutionPlan, compile_plan
from ..engine.runtime.reference import reference_handlers
from ..engine.training.materialize import ForecastPolicy, resolve_forecast_data
from ..engine.training.handlers import persist_forecast_binding, reference_component


class SDKError(ValueError):
    """Stable application error; raw dependency exceptions are not exposed."""
    def __init__(self, code: str, message: str):
        self.code=code
        super().__init__(message)


@dataclass(frozen=True)
class RunSubmission:
    record: RunRecord
    manifest: RunManifest | None
    reused: bool


class ResearchClient:
    """A synchronous local facade over the same validated engine and artifact store.

    Plan creation and discovery do not open source data. Binding is an explicit
    trusted caller operation, and submission takes only immutable verified
    artifact references. No implicit refetch, training, network or live orders.
    """

    def __init__(self, registry:Registry, executor:LocalExecutor, artifacts:ArtifactStore):
        if executor.registry is not registry:
            raise SDKError("configuration","Executor and SDK must use the same trusted registry")
        self.registry,self.executor,self.artifacts=registry,executor,artifacts

    @classmethod
    def local(cls,root,*,code_sha256: str,registry=None,evaluation_policy=None,
              validation_policy=ValidationPolicy(),allow_network=False):
        root=Path(root)
        registry=builtin_registry() if registry is None else registry
        try:
            artifacts=ArtifactStore(root/"artifacts")
            runtime=LocalRunStore(root/"runtime")
            execution_identity=(evaluation_runtime_sha256(code_sha256,evaluation_policy)
                                if evaluation_policy is not None else code_sha256)
            handlers=reference_handlers(artifacts,code_sha256,registry,evaluation_policy=evaluation_policy)
            executor=LocalExecutor(runtime,registry,handlers,code_sha256=execution_identity,
                                   policy=validation_policy,allow_network=allow_network)
        except (ValueError,TypeError,OSError):
            raise SDKError("configuration","Invalid local runtime configuration") from None
        return cls(registry,executor,artifacts)

    def discover(self, family=None):
        try:return self.registry.discover(family=family)
        except ValueError:raise SDKError("invalid_component","Unknown component family") from None

    def describe(self,component_id,*,family=None,version=None):
        try:return self.registry.inspect(component_id,family=family,version=version)
        except (LookupError,ValueError):raise SDKError("unknown_component","Unknown component identity/family/version") from None

    def validate(self,spec):
        return validate(spec,self.registry,policy=self.executor.policy)

    def plan(self,spec,*,backtest_policies=None):
        try:return compile_plan(spec,self.registry,backtest_policies=backtest_policies,policy=self.executor.policy)
        except (ValueError,TypeError):raise SDKError("invalid_plan","Invalid research specification or explicit policy; inspect validate() for details") from None

    def put_artifact(self,kind,payload):
        try:return self.artifacts.put(kind,payload)
        except (ValueError,TypeError,OSError):raise SDKError("invalid_artifact","Artifact payload could not be persisted") from None

    def bind_backtest(self,plan,scope,provider):
        """Explicit authorized snapshot capture into a frozen replay binding."""
        try:
            plan.verify_registry(self.registry,policy=self.executor.policy)
            leaf=leaf_spec(plan,scope)
            descriptor=self.registry.lookup(leaf.plan.data.dataset.id,family="dataset",version=leaf.plan.data.dataset.version)
            if descriptor.manifest.network_required and not self.executor.allow_network:
                raise ValueError("Network provider not authorized")
            policy=dict(plan.backtest_policies)[scope]
            return persist_replay_binding(self.artifacts,plan,scope,resolve_replay_snapshots(provider,policy,leaf))
        except (ValueError,TypeError,LookupError,OSError):
            raise SDKError("invalid_binding","Unable to bind exact point-in-time replay snapshots") from None

    def bind_forecast(self,plan,scope,provider,policy:ForecastPolicy,*,task=None):
        """Bind exact origin/label snapshots under explicit caller policy."""
        try:
            plan.verify_registry(self.registry,policy=self.executor.policy)
            leaf=leaf_spec(plan,scope)
            data=leaf.plan.data
            descriptor=self.registry.lookup(data.dataset.id,family="dataset",version=data.dataset.version)
            if descriptor.manifest.network_required and not self.executor.allow_network:
                raise ValueError("Network provider not authorized")
            task=reference_component(leaf.plan.task.component) if task is None else task
            bound=resolve_forecast_data(provider,data,leaf.plan.task,task,leaf.as_of,policy)
            return persist_forecast_binding(self.artifacts,bound,f"dataset:{scope}.bind-data")
        except (ValueError,TypeError,LookupError,OSError):
            raise SDKError("invalid_binding","Unable to bind exact point-in-time forecast snapshots") from None

    def _resolved(self,plan,bindings):
        if not isinstance(plan,ExecutionPlan) or not isinstance(bindings,Mapping):
            raise SDKError("invalid_binding","Expected compiled plan and explicit artifact reference mapping")
        try:
            for stage in plan.stages:
                for binding in stage.inputs:
                    if binding.digest_key is not None:
                        ref=bindings[binding.digest_key]
                        if ref.digest!=binding.external_ref:
                            raise ValueError("External artifact differs from plan reference")
            return {key:self.artifacts.artifact_value(ref) for key,ref in bindings.items()}
        except (ValueError,TypeError,KeyError,AttributeError,OSError):
            raise SDKError("invalid_binding","Missing, corrupt or mismatched immutable input artifact") from None

    def _result(self,plan,result):
        record=result.record
        manifest=self.artifacts.publish_run(plan,record) if record.status in ("succeeded","failed","cancelled") else None
        return RunSubmission(record,manifest,result.reused)

    def submit(self,plan,bindings):
        try:return self._result(plan,self.executor.submit(plan,self._resolved(plan,bindings)))
        except SDKError:raise
        except (ValueError,TypeError,OSError):raise SDKError("execution_rejected","Execution rejected or terminal evidence could not be published") from None

    def retry(self,plan,bindings,*,after_attempt):
        try:return self._result(plan,self.executor.retry(plan,self._resolved(plan,bindings),after_attempt=after_attempt))
        except SDKError:raise
        except (ValueError,TypeError,OSError):raise SDKError("execution_rejected","Retry rejected or terminal evidence could not be published") from None

    def status(self,run_id):
        try:
            record=self.executor.store.read(run_id)
            if record is None:raise ValueError
            return record
        except (ValueError,TypeError,OSError):raise SDKError("unknown_run","Run not found or record is invalid") from None

    def cancel(self,run_id,*,attempt=None):
        try:return self.executor.cancel(run_id,attempt=attempt)
        except (ValueError,TypeError,OSError):raise SDKError("cancel_rejected","Cancellation rejected") from None

    def list_artifacts(self,run_id,attempt=None):
        try:return self.artifacts.read_manifest(run_id,attempt)
        except (ValueError,TypeError,OSError):raise SDKError("missing_evidence","Verified terminal run manifest unavailable") from None

    def get_artifact(self,ref):
        try:return self.artifacts.read_record(ref)
        except (ValueError,TypeError,OSError):raise SDKError("missing_evidence","Verified artifact unavailable") from None

    def freeze_hypothesis(self,plan,bindings,roles,cohort,*,evaluation_policy=None,
                          minimum_matched_fraction=1.0,require_interval=True):
        """Persist protocol before executing; never make a retrospective claim."""
        try:
            resolved=self._resolved(plan,bindings)
            identity=ExecutionBinding(plan,{key:value.digest for key,value in resolved.items()},self.executor.code_sha256)
            return freeze_protocol(self.artifacts,identity,roles,cohort,evaluation_policy=evaluation_policy,
                                   minimum_matched_fraction=minimum_matched_fraction,require_interval=require_interval)
        except SDKError:raise
        except (ValueError,TypeError,OSError):raise SDKError("protocol_rejected","Hypothesis protocol could not be frozen") from None

    def finalize_hypothesis(self,protocol_ref,links):
        """Use verified first terminal attempts under a previously frozen protocol."""
        try:return persist_hypothesis_result(self.artifacts,protocol_ref,links)
        except (ValueError,TypeError,OSError):raise SDKError("protocol_rejected","Hypothesis evidence could not be finalized") from None

    def compare(self,baseline,candidates):
        try:return compare_runs(self.artifacts,baseline,candidates)
        except (ValueError,TypeError,OSError):raise SDKError("comparison_rejected","Saved evidence is missing or incompatible for comparison") from None

    def report(self,baseline,candidates,*,asset=None):
        try:return render_svg(self.compare(baseline,candidates),asset=asset)
        except SDKError:raise
        except (ValueError,TypeError,OSError):raise SDKError("report_rejected","Saved comparison cannot be rendered") from None


__all__=["ResearchClient","SDKError","RunSubmission","ResearchSpec","ComponentRef","DataPlan","TaskPlan",
         "TimeRange","Budget","BacktestPlan","TrainPlan","InferPlan","EvaluatePlan","BenchmarkPlan","HypothesisPlan",
         "BacktestPolicy","ForecastPolicy","EvaluationPolicy","ArtifactRef","RunSelection","RunLink","ArmRole","to_jsonable"]
