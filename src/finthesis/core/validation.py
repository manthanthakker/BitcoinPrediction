"""Metadata-only composition validation. No plugin imports or external I/O.

A successful result is a validated *plan*, not proof that data, dependencies,
rights, credentials, resources, or checkpoints are available. Those requirements
remain explicit for a trusted execution layer. Defaults are materialized before
fingerprinting; validation is deterministic and never executes components.
"""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Literal, Mapping

from .registry import ComponentDescriptor, Parameter, Registry, ResourceHints
from .research_spec import (
    BacktestPlan, BenchmarkPlan, ComponentRef, DataPlan, EvaluatePlan,
    HypothesisPlan, InferPlan, ResearchSpec, TaskPlan, TrainPlan,
)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    path: str
    message: str
    severity: Literal["error", "warning"]


@dataclass(frozen=True)
class ComponentRequirement:
    path: str
    id: str
    version: str
    dependencies: tuple[str, ...]
    optional_dependencies: tuple[str, ...]
    resources: ResourceHints
    network_required: bool
    code_license: str
    data_license: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    spec: ResearchSpec | None
    issues: tuple[ValidationIssue, ...]
    requirements: tuple[ComponentRequirement, ...]

    @property
    def valid(self) -> bool:
        return self.spec is not None and not any(i.severity == "error" for i in self.issues)


@dataclass(frozen=True)
class ValidationPolicy:
    """Optional caller-declared resource ceilings, not detected availability."""

    max_cpu_cores: int | None = None
    max_gpus: int | None = None
    max_memory_mb: int | None = None
    allow_local_files: bool = True

    def __post_init__(self) -> None:
        for name in ("max_cpu_cores", "max_gpus", "max_memory_mb"):
            value = getattr(self, name)
            minimum = 0 if name == "max_gpus" else 1
            if value is not None and (type(value) is not int or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if type(self.allow_local_files) is not bool:
            raise ValueError("allow_local_files must be boolean")


def _matches(value: object, kind: str) -> bool:
    if kind == "string":
        return type(value) is str
    if kind == "integer":
        return type(value) is int
    if kind == "number":
        if type(value) not in (int, float):
            return False
        try:
            return isfinite(value)
        except OverflowError:
            return False
    if kind == "boolean":
        return type(value) is bool
    if kind == "array":
        return isinstance(value, (tuple, list))
    if kind == "object":
        return isinstance(value, Mapping)
    return False


def _parameter_error(parameter: Parameter, value: object) -> str | None:
    if not _matches(value, parameter.type):
        return f"Expected {parameter.type}"
    if parameter.type == "integer":
        try:
            finite = isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            return "Expected representable finite integer"
    if parameter.type in ("integer", "number"):
        if parameter.minimum is not None and value < parameter.minimum:
            return f"Expected >= {parameter.minimum}"
        if parameter.maximum is not None and value > parameter.maximum:
            return f"Expected <= {parameter.maximum}"
        if parameter.exclusive_minimum is not None and value <= parameter.exclusive_minimum:
            return f"Expected > {parameter.exclusive_minimum}"
        if parameter.exclusive_maximum is not None and value >= parameter.exclusive_maximum:
            return f"Expected < {parameter.exclusive_maximum}"
    elif parameter.type == "string" and parameter.required and not value.strip():
        return "Required string must be nonempty"
    elif parameter.type == "array" and parameter.item_type:
        if any(not _matches(item, parameter.item_type) for item in value):
            return f"Expected array of {parameter.item_type} values"
    return None


def _calendar_instant(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Calendar timestamps must be ISO-8601 strings")
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None:
        raise ValueError("Calendar timestamps must be timezone-aware")
    return instant.astimezone(timezone.utc)


def _calendar_delay(value: object) -> timedelta:
    if not isinstance(value, Mapping) or any(
        key not in ("days", "seconds", "microseconds", "milliseconds", "minutes", "hours", "weeks")
        or not _matches(amount, "number") for key, amount in value.items()
    ):
        raise ValueError("Delivery delay must be a JSON object of finite timedelta units")
    result = timedelta(**value)
    if result < timedelta(0):
        raise ValueError("Delivery delay cannot be negative")
    return result


def _check_calendar(record: object, calendar_id: str, plan: DataPlan) -> None:
    """Statically validate the SessionCalendar constructor's JSON counterpart."""
    if not isinstance(record, Mapping):
        raise ValueError("Explicit session calendar must be an object")
    required = {"id", "start", "end", "closes"}
    if not required <= record.keys() or record.keys() - (required | {"delivery_delay"}):
        raise ValueError("Explicit session calendar requires id, start, end, closes; delivery_delay optional")
    if record["id"] == "utc_daily":
        raise ValueError("Omit the calendar object for the reserved utc_daily calendar")
    if not isinstance(record["id"], str) or not record["id"].strip() or record["id"] != calendar_id:
        raise ValueError("Dataset calendar ID differs from research calendar")
    start, end = _calendar_instant(record["start"]), _calendar_instant(record["end"])
    if not start <= plan.interval.start < plan.interval.end <= end or start >= end:
        raise ValueError("Data interval exceeds explicit calendar coverage")
    if not isinstance(record["closes"], (tuple, list)):
        raise ValueError("Session closes must be an array of timezone-aware timestamps")
    closes = tuple(_calendar_instant(value) for value in record["closes"])
    if (not closes or any(not start <= close < end for close in closes)
            or any(left >= right for left, right in zip(closes, closes[1:]))):
        raise ValueError("Session closes must be nonempty, ordered, unique and within coverage")
    if not any(plan.interval.start <= close < plan.interval.end for close in closes):
        raise ValueError("Explicit calendar contains no sessions in requested interval")
    if "delivery_delay" in record:
        _calendar_delay(record["delivery_delay"])


def _cohort(plan: object) -> tuple[object, ...]:
    """Only comparable static facts; artifact contents remain unresolved."""
    data = getattr(plan, "data", None)
    task = getattr(plan, "task", None)
    return (
        (tuple(sorted(data.assets)), data.interval) if data is not None else None,
        (task.component, task.horizon, task.horizon_unit, task.price_field) if task is not None else None,
        getattr(plan, "evidence_kind", None),
    )


class _Validator:
    def __init__(self, registry: Registry, policy: ValidationPolicy) -> None:
        self.registry, self.policy = registry, policy
        self.issues: list[ValidationIssue] = []
        self.requirements: list[ComponentRequirement] = []

    def error(self, code: str, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(code, path, message, "error"))

    def warn(self, code: str, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(code, path, message, "warning"))

    def require(self, ref: ComponentRef, spec: ResearchSpec, path: str
                ) -> tuple[ComponentRef, ComponentDescriptor | None]:
        try:
            descriptor = self.registry.lookup(ref.id, family=ref.kind, version=ref.version)
        except LookupError as error:
            self.error("component_resolution", path, str(error))
            return ref, None
        supplied = dict(ref.parameters)
        declared = {p.name: p for p in descriptor.parameters}
        for name in sorted(supplied.keys() - declared.keys()):
            self.error("unknown_parameter", f"{path}.parameters.{name}", "Parameter is not declared")
        values = {}
        invalid = False
        for name, parameter in declared.items():
            if name in supplied:
                value = supplied[name]
            elif parameter.default is not None:
                value = parameter.default
            elif parameter.required:
                self.error("missing_parameter", f"{path}.parameters.{name}", "Required parameter missing")
                invalid = True
                continue
            else:
                continue
            message = _parameter_error(parameter, value)
            if message:
                self.error("invalid_parameter", f"{path}.parameters.{name}", message)
                invalid = True
            if not message and parameter.type == "number":
                value = float(value) or 0.0
            elif not message and parameter.type == "array" and parameter.item_type == "number":
                value = tuple(float(item) or 0.0 for item in value)
            values[name] = value
        comp = descriptor.compatibility
        if not invalid:
            for left, right in comp.parameter_less_than:
                if left in values and right in values and not values[left] < values[right]:
                    self.error("parameter_relation", f"{path}.parameters.{left}",
                               f"{left} must be less than {right}")
            if comp.fields_parameter and comp.fields_parameter in values:
                fields = values[comp.fields_parameter]
                if (not fields or any(not isinstance(v, str) or not v.strip() for v in fields)
                        or len(set(fields)) != len(fields)):
                    self.error("invalid_feature_fields", f"{path}.parameters.{comp.fields_parameter}",
                               "Feature field names must be nonempty and unique")
        m, r = descriptor.manifest, descriptor.resources
        if m.network_required and not spec.budget.allow_network:
            self.error("network_budget", path, "Component requires network but the spec disallows it")
        if r.local_files_required and not self.policy.allow_local_files:
            self.error("local_file_policy", path, "Local-file requirement exceeds declared validation policy")
        for name, requirement, ceiling in (
            ("cpu_cores", r.cpu_cores, self.policy.max_cpu_cores),
            ("gpus", r.gpus, self.policy.max_gpus),
            ("memory_mb", r.memory_mb, self.policy.max_memory_mb),
        ):
            if ceiling is not None and requirement is not None and requirement > ceiling:
                self.error("resource_limit", path, f"{name} requirement {requirement} exceeds declared ceiling {ceiling}")
            elif ceiling is not None and requirement is None:
                self.warn("resource_unknown", path, f"{name} requirement is unspecified")
        license = comp.data_license
        if comp.data_license_parameter:
            candidate = values.get(comp.data_license_parameter)
            if isinstance(candidate, str) and candidate.strip():
                license = candidate
        if ref.kind == "dataset":
            self.warn("snapshot_unverified", path, "Resolve and verify the requested snapshot at execution time")
            if (not license or license != license.strip()
                    or license.strip().upper() in ("UNKNOWN", "NONE", "NOASSERTION")):
                self.error("data_license_missing", path, "Declare an explicit dataset license before execution")
            else:
                self.warn("data_rights_unverified", path, "Data license is declared; usage rights are not verified")
        if descriptor.manifest.dependencies or descriptor.optional_dependencies:
            self.warn("dependencies_unverified", path, "Declared dependencies are not probed or installed")
        if r.local_files_required:
            self.warn("local_files_unverified", path, "Local file availability and access rights are not verified")
        if m.network_required:
            self.warn("network_unverified", path, "Network declaration is not authorization or a connectivity check")
        self.requirements.append(ComponentRequirement(path, m.id, m.version, m.dependencies,
                                                      descriptor.optional_dependencies, r, m.network_required,
                                                      m.license, license))
        # Preserve original extraneous values for diagnostics; never return a
        # validated plan if any error was recorded.
        values.update({name: supplied[name] for name in supplied.keys() - declared.keys()})
        return replace(ref, parameters=values), descriptor

    def fields(self, required: tuple[str, ...], known: set[str], dynamic: bool, path: str) -> None:
        absent = sorted(set(required) - known)
        if absent:
            message = f"Required fields not declared by selected data/features: {', '.join(absent)}"
            if dynamic:
                self.warn("fields_unverified", path, message)
            else:
                self.error("missing_fields", path, message)

    def data(self, plan: DataPlan, spec: ResearchSpec, path: str
             ) -> tuple[DataPlan, set[str], bool, dict[str, list[ComponentRef]]]:
        dataset, desc = self.require(plan.dataset, spec, f"{path}.dataset")
        fields = set(desc.compatibility.provided_fields) if desc else set()
        dynamic = not fields
        if desc:
            comp = desc.compatibility
            if comp.supported_assets and not set(plan.assets) <= set(comp.supported_assets):
                self.error("unsupported_asset", f"{path}.assets", "Dataset does not support all requested assets")
            if comp.calendar_parameter and comp.calendar_parameter in dataset.parameters:
                record = dataset.parameters[comp.calendar_parameter]
                try:
                    _check_calendar(record, spec.calendar, plan)
                    if (comp.delivery_delay_parameter in dataset.parameters
                            and _calendar_delay(dataset.parameters[comp.delivery_delay_parameter]) != timedelta(0)):
                        raise ValueError("Explicit session calendar supplies its own delivery delay")
                except (ValueError, TypeError, OverflowError) as error:
                    self.error("invalid_calendar", f"{path}.dataset.parameters.{comp.calendar_parameter}", str(error))
                else:
                    self.warn("calendar_unverified", f"{path}.dataset",
                              "Declared calendar shape checked; completeness and actual session dates are unverified")
            elif comp.calendars and spec.calendar not in comp.calendars:
                self.error("calendar_mismatch", f"{path}.dataset", "Calendar is not supported by dataset")
            elif not comp.calendars:
                self.warn("calendar_unverified", f"{path}.dataset", "Dataset calendar compatibility is unspecified")
            if comp.delivery_delay_parameter in dataset.parameters:
                try:
                    _calendar_delay(dataset.parameters[comp.delivery_delay_parameter])
                except (ValueError, TypeError, OverflowError) as error:
                    self.error("invalid_delivery_delay", f"{path}.dataset.parameters.{comp.delivery_delay_parameter}", str(error))
        if plan.interval.end > spec.as_of or plan.interval.start >= plan.interval.end:
            self.error("invalid_range", f"{path}.interval", "Expected start < end <= as_of")
        refs = []
        producers: dict[str, list[ComponentRef]] = {}
        for index, ref in enumerate(plan.features):
            feature_path = f"{path}.features[{index}]"
            feature, desc = self.require(ref, spec, feature_path)
            refs.append(feature)
            if not desc:
                dynamic = True
                continue
            comp = desc.compatibility
            self.fields(comp.required_fields, fields, dynamic, feature_path)
            for output in comp.provided_fields:
                if output in producers:
                    self.error("ambiguous_feature", feature_path, f"Multiple features produce {output!r}")
                producers.setdefault(output, []).append(feature)
            fields.update(comp.provided_fields)
            if not comp.provided_fields:
                dynamic = True
                self.warn("fields_unverified", feature_path, "Feature outputs are unspecified")
        try:
            normalized = replace(plan, dataset=dataset, features=tuple(refs))
        except ValueError as error:
            self.error("normalization_conflict", path, str(error))
            normalized = plan
        return normalized, fields, dynamic, producers

    def task(self, plan: TaskPlan, spec: ResearchSpec, path: str
             ) -> tuple[TaskPlan, ComponentDescriptor | None, tuple[str, ...]]:
        ref, desc = self.require(plan.component, spec, f"{path}.component")
        outputs = ()
        if desc:
            comp = desc.compatibility
            outputs = comp.task_outputs or tuple(cap for cap in desc.manifest.capabilities
                                                  if cap in ("point", "probability", "quantile"))
            if comp.horizon_units and plan.horizon_unit not in comp.horizon_units:
                self.error("horizon_mismatch", path, "Task does not support the requested horizon unit")
            if not outputs:
                self.warn("task_output_unverified", path, "Task output kind is unspecified")
        return replace(plan, component=ref), desc, outputs

    def check_task(self, desc: ComponentDescriptor, task: TaskPlan, outputs: tuple[str, ...], path: str) -> None:
        comp = desc.compatibility
        supported = comp.task_outputs or tuple(cap for cap in desc.manifest.capabilities
                                                if cap in ("point", "probability", "quantile"))
        if comp.horizon_units and task.horizon_unit not in comp.horizon_units:
            self.error("horizon_mismatch", path, "Component does not support the task horizon unit")
        if comp.supported_tasks and task.component.id not in comp.supported_tasks:
            self.error("task_mismatch", path, "Component does not support the selected task")
        if outputs and supported and not set(outputs) <= set(supported):
            self.error("output_mismatch", path, "Component does not support the task output kind")
        elif not supported:
            self.warn("task_output_unverified", path, "Supported task output kinds are unspecified")

    def evaluators(self, refs: tuple[ComponentRef, ...], spec: ResearchSpec, path: str,
                   evidence: str, task: TaskPlan | None = None, outputs: tuple[str, ...] = (),
                   currency: str | None = None) -> tuple[ComponentRef, ...]:
        result = []
        metrics: set[str] = set()
        for index, ref in enumerate(refs):
            item_path = f"{path}[{index}]"
            ref, desc = self.require(ref, spec, item_path)
            result.append(ref)
            if not desc:
                continue
            comp = desc.compatibility
            for name, _ in comp.metrics:
                if name in metrics:
                    self.error("ambiguous_metric", item_path, f"Multiple evaluators produce metric {name!r}")
                metrics.add(name)
            if comp.evidence_kinds and evidence not in comp.evidence_kinds:
                self.error("evidence_mismatch", item_path, f"Evaluator cannot consume {evidence} evidence")
            elif not comp.evidence_kinds:
                self.warn("evidence_unverified", item_path, "Evaluator evidence kind is unspecified")
            if task:
                self.check_task(desc, task, outputs, item_path)
            if currency and comp.currency_parameter and ref.parameters.get(comp.currency_parameter) != currency:
                self.error("currency_mismatch", item_path, "Evaluator currency differs from backtest currency")
        return tuple(result)

    def leaf(self, spec: ResearchSpec, path: str) -> ResearchSpec:
        plan = spec.plan
        if isinstance(plan, (BacktestPlan, TrainPlan, InferPlan)):
            data, fields, dynamic, producers = self.data(plan.data, spec, f"{path}.data")
        if isinstance(plan, BacktestPlan):
            strategy, desc = self.require(plan.strategy, spec, f"{path}.strategy")
            if desc:
                comp = desc.compatibility
                self.fields(comp.required_fields, fields, dynamic, f"{path}.strategy")
                if comp.asset_parameter:
                    asset = strategy.parameters.get(comp.asset_parameter)
                    if len(data.assets) != 1 or asset not in data.assets:
                        self.error("asset_mismatch", f"{path}.strategy", "Strategy asset must match the single requested asset")
                for output, own, feature_param in comp.feature_parameter_matches:
                    candidates = producers.get(output, [])
                    if len(candidates) == 1:
                        selected = candidates[0]
                        if selected.parameters.get(feature_param) != strategy.parameters.get(own):
                            self.error("feature_parameter_mismatch", f"{path}.strategy",
                                       f"{own} must match producing feature's {feature_param}")
                    elif not candidates and not dynamic:
                        self.error("missing_feature", f"{path}.strategy", f"Required producing feature {output!r} absent")
                    elif not candidates:
                        self.warn("feature_unverified", f"{path}.strategy", f"Cannot verify producing feature {output!r}")
            evaluators = self.evaluators(plan.evaluators, spec, f"{path}.evaluators", "portfolio",
                                         currency=plan.currency)
            plan = replace(plan, data=data, strategy=strategy, evaluators=evaluators)
        elif isinstance(plan, (TrainPlan, InferPlan)):
            task, _, outputs = self.task(plan.task, spec, f"{path}.task")
            self.fields((task.price_field,), fields, dynamic, f"{path}.task.price_field")
            model, desc = self.require(plan.model, spec, f"{path}.model")
            if desc:
                self.check_task(desc, task, outputs, f"{path}.model")
                comp = desc.compatibility
                required = comp.required_fields
                fields_param = model.parameters.get(comp.fields_parameter, ()) if comp.fields_parameter else ()
                if isinstance(fields_param, tuple) and all(isinstance(value, str) for value in fields_param):
                    required += fields_param
                self.fields(required, fields, dynamic, f"{path}.model")
                caps = desc.manifest.capabilities
                if isinstance(plan, TrainPlan) and "inference-only" in caps:
                    self.error("operation_mismatch", f"{path}.model", "Inference-only model cannot be trained")
                elif isinstance(plan, TrainPlan) and "trainable" not in caps:
                    self.warn("operation_unverified", f"{path}.model", "Model training capability is unspecified")
                if isinstance(plan, InferPlan):
                    if comp.checkpoint == "required" and plan.checkpoint is None:
                        self.error("checkpoint_required", f"{path}.checkpoint", "Trainable model requires fitted checkpoint")
                    if comp.checkpoint == "forbidden" and plan.checkpoint is not None:
                        self.error("checkpoint_unexpected", f"{path}.checkpoint", "Selected model accepts no checkpoint")
                    if comp.checkpoint is None:
                        self.warn("checkpoint_unverified", f"{path}.checkpoint", "Model checkpoint requirement is unspecified")
            if isinstance(plan, InferPlan) and plan.checkpoint:
                self.warn("checkpoint_unverified", f"{path}.checkpoint", "Checkpoint availability and identity not verified")
            if isinstance(plan, InferPlan) and plan.mode == "live":
                self.warn("live_data_unverified", path, "Live data capability, freshness and execution permissions not verified")
            plan = replace(plan, data=data, task=task, model=model)
        elif isinstance(plan, EvaluatePlan):
            task, outputs = plan.task, ()
            if task:
                task, _, outputs = self.task(task, spec, f"{path}.task")
            evaluators = self.evaluators(plan.evaluators, spec, f"{path}.evaluators",
                                         plan.evidence_kind, task, outputs)
            self.warn("evidence_unverified", path, "Evidence artifact access, identity and settlement not verified")
            plan = replace(plan, evaluators=evaluators, task=task)
        return replace(spec, plan=plan)

    def visit(self, spec: ResearchSpec, path: str = "plan") -> ResearchSpec:
        if isinstance(spec.plan, (BenchmarkPlan, HypothesisPlan)):
            benchmark = spec.plan.benchmark if isinstance(spec.plan, HypothesisPlan) else spec.plan
            base_path = f"{path}.benchmark" if isinstance(spec.plan, HypothesisPlan) else path
            experiments = tuple(self.leaf(child, f"{base_path}.experiments[{i}].plan")
                                for i, child in enumerate(benchmark.experiments))
            reference = _cohort(experiments[0].plan)
            for i, child in enumerate(experiments[1:], 1):
                if _cohort(child.plan) != reference:
                    report = self.error if isinstance(spec.plan, HypothesisPlan) else self.warn
                    report("cohort_mismatch", f"{base_path}.experiments[{i}].plan",
                           "Static asset/date/task/horizon/evidence cohort differs from first experiment")
            mapping = {before.fingerprint(): after.fingerprint()
                       for before, after in zip(benchmark.experiments, experiments)}
            normalized = replace(benchmark, experiments=experiments, baseline=mapping[benchmark.baseline])
            if isinstance(spec.plan, HypothesisPlan):
                # Explicit evaluator metrics must support the hypothesis's
                # declared direction in each arm. Train/infer arms cannot
                # prove metrics until separate evaluation evidence exists.
                for i, child in enumerate(experiments):
                    refs = getattr(child.plan, "evaluators", ())
                    declared = []
                    for ref in refs:
                        try:
                            desc = self.registry.lookup(ref.id, family="evaluator", version=ref.version)
                        except LookupError:
                            continue
                        declared.extend(desc.compatibility.metrics)
                    child_path = f"{base_path}.experiments[{i}]"
                    names = dict(declared)
                    if declared and names.get(spec.plan.metric) != spec.plan.direction:
                        self.error("metric_mismatch", child_path, "Hypothesis metric/direction not declared by evaluators")
                    elif not declared:
                        self.warn("metric_unverified", child_path, "Hypothesis metric availability and direction unverified")
                return replace(spec, plan=replace(spec.plan, benchmark=normalized,
                                                  candidate=mapping[spec.plan.candidate]))
            return replace(spec, plan=normalized)
        return self.leaf(spec, path)


def validate(spec: ResearchSpec | Mapping[str, object], registry: Registry,
             *, policy: ValidationPolicy = ValidationPolicy()) -> ValidationResult:
    """Dry-run a plan using only registry metadata; no files/models are opened."""
    validator = _Validator(registry, policy)
    if not isinstance(spec, ResearchSpec):
        try:
            spec = ResearchSpec.from_dict(spec)
        except (TypeError, ValueError, OverflowError) as error:
            validator.error("invalid_spec", "spec", str(error))
            return ValidationResult(None, tuple(validator.issues), ())
    try:
        normalized = validator.visit(spec)
    except (TypeError, ValueError, OverflowError) as error:
        validator.error("normalization_conflict", "plan", str(error))
        normalized = None
    if any(issue.severity == "error" for issue in validator.issues):
        normalized = None
    return ValidationResult(normalized, tuple(validator.issues), tuple(validator.requirements))
