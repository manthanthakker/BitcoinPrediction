"""Reusable fixture-driven plugin checks. Never import a descriptor entry point.

A contributor supplies a reviewed instance and tiny deterministic inputs.
These checks supplement algorithm-specific golden cases, not replace them.
"""

from datetime import timedelta
from inspect import Parameter, signature
from math import isfinite
from numbers import Real

from finthesis.core.contracts import (
    DatasetProvider, Evaluator, Feature, Model, Strategy, Task, TrainableModel,
)
from finthesis.core.label_contracts import LabelTask

_PROTOS = {"dataset": DatasetProvider, "feature": Feature, "task": Task,
           "model": Model, "strategy": Strategy, "evaluator": Evaluator}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def finite(value):
    try:
        return not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
    except OverflowError:
        return False


def descriptor_contract(descriptor, instance, manifest=None):
    """Check registration identity, metadata and declared interface."""
    actual = manifest if manifest is not None else getattr(instance, "manifest", None)
    require(actual == descriptor.manifest, "Implementation manifest diverges from catalog")
    cls = type(instance)
    require(descriptor.entry_point == f"{cls.__module__}:{cls.__name__}", "Entry point diverges from explicit instance")
    require(isinstance(instance, _PROTOS[actual.family]), "Missing component interface")
    if actual.family == "model" and "trainable" in actual.capabilities:
        require(isinstance(instance, TrainableModel), "Trainable capability requires fit")
    params = descriptor.payload()["parameters"]
    require(params["additionalProperties"] is False, "Parameter schema must reject unknown fields")
    constructor = signature(cls).parameters
    arbitrary_keywords = any(param.kind == Parameter.VAR_KEYWORD for param in constructor.values())
    declared = {parameter.name: parameter for parameter in descriptor.parameters}
    for name, parameter in declared.items():
        require(name in constructor or arbitrary_keywords, f"Undeclared constructor parameter {name}")
        if name in constructor and constructor[name].default is not Parameter.empty:
            default = constructor[name].default
            if parameter.default is not None and type(default) in (str, int, float, bool):
                require(parameter.default == default, f"Parameter default drift for {name}")
    for name, parameter in constructor.items():
        if parameter.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY) and parameter.default is Parameter.empty:
            require(name in declared and declared[name].required, f"Missing required constructor parameter {name}")
    return actual


def observation_contract(rows, cutoff, fields=()):
    keys = set()
    for row in rows:
        key = (row.asset, row.observed_at)
        require(isinstance(row.asset, str) and bool(row.asset.strip()), "Invalid asset")
        require(key not in keys, "Duplicate observation index")
        keys.add(key)
        require(row.observed_at <= row.available_at <= cutoff, "Observation unavailable at cutoff")
        require(set(fields) <= set(row.values), "Declared output fields missing")
        require(bool(row.values) and all(finite(v) for v in row.values.values()), "Invalid observation values")
    return keys


def dataset_contract(descriptor, provider, request, manifest=None):
    descriptor_contract(descriptor, provider, manifest)
    result = provider.snapshot(request)
    require(result == provider.snapshot(request), "Dataset snapshot is not deterministic")
    # Built-in market providers normalize asset spelling; verify the requested
    # scope, not merely self-consistency with a provider-returned request.
    original_assets = tuple(sorted(asset.strip().upper() for asset in request.assets))
    actual_assets = tuple(sorted(asset.strip().upper() for asset in result.request.assets))
    require((actual_assets, result.request.start, result.request.end, result.request.as_of,
             result.request.calendar) == (original_assets, request.start, request.end, request.as_of,
                                           request.calendar), "Dataset snapshot request scope mismatch")
    require(bool(result.observations), "Fixture had no observations")
    observation_contract(result.observations, request.as_of, descriptor.compatibility.provided_fields)
    require(result.metadata is not None, "Missing dataset provenance")
    require(result.metadata.provider_id == descriptor.manifest.id, "Dataset provider identity mismatch")
    require(result.metadata.calendar == request.calendar, "Snapshot calendar mismatch")
    for hash_value in (result.metadata.source_sha256, result.metadata.snapshot_sha256):
        require(len(hash_value) == 64 and all(c in "0123456789abcdef" for c in hash_value),
                "Invalid provenance hash")
    for row in result.observations:
        require(row.asset in result.request.assets and request.start <= row.observed_at < request.end,
                "Observation outside request")


def feature_contract(descriptor, feature, context, prefix_context=None):
    """Use a fixture with a complete historical prefix and a future extension."""
    descriptor_contract(descriptor, feature)
    result = feature.transform(context)
    require(result == feature.transform(context), "Feature output is not deterministic")
    require(bool(result.rows), "Fixture produced no features")
    keys = observation_contract(result.rows, context.as_of, descriptor.compatibility.provided_fields)
    source = {(r.asset, r.observed_at): r for r in context.observations}
    require(keys <= source.keys(), "Feature emitted an unknown source index")
    for row in result.rows:
        require(row.available_at >= source[row.asset, row.observed_at].available_at,
                "Feature precedes source availability")
    if prefix_context is not None:
        before = feature.transform(prefix_context)
        full_prefix = tuple(r for r in result.rows if r.available_at <= prefix_context.as_of)
        require(before.rows == full_prefix, "Future data changed historical feature results")


def task_contract(descriptor, task, manifest, request, observations, cutoff):
    descriptor_contract(descriptor, task, manifest)
    defined = task.define(request)
    require(defined.request == request, "Task definition changed requested horizon")
    require(defined.output_kind in descriptor.compatibility.task_outputs, "Undeclared task output")
    require(isinstance(task, LabelTask), "Reference supervised task lacks label contract")
    labels = task.labels(request, observations, cutoff)
    require(labels == task.labels(request, observations, cutoff), "Labels are not deterministic")
    require(bool(labels), "Fixture produced no labels")
    keys = set()
    for label in labels:
        key = label.asset, label.origin_at, label.target_end
        require(key not in keys, "Duplicate label index")
        keys.add(key)
        require(label.origin_at < label.target_end <= label.settled_at <= cutoff, "Unsettled label")
        require(finite(label.value), "Invalid label value")
        if defined.output_kind == "probability":
            require(label.value in (0, 1), "Nonbinary direction label")
    prior_cutoff = min(label.settled_at for label in labels) - timedelta(microseconds=1)
    require(not task.labels(request, observations, prior_cutoff), "Future label leaked before settlement")


def model_contract(descriptor, model, inference, training=None):
    descriptor_contract(descriptor, model)
    state = model.fit(training) if training is not None else None
    require(not hasattr(inference, "labels"), "Inference contains labels")
    result = model.predict(state, inference)
    require(result == model.predict(state, inference), "Model inference is not deterministic")
    if training is not None:
        require(result == model.predict(model.fit(training), inference), "Repeated fixed-seed fit changed predictions")
    require(bool(result.rows), "Fixture produced no predictions")
    actual_assets = set()
    for row in result.rows:
        require(row.asset not in actual_assets, "Duplicate prediction index")
        actual_assets.add(row.asset)
        require(row.origin_at == inference.origin_at and row.target_end == inference.target_ends.get(row.asset),
                "Prediction index mismatch")
        kind = inference.task.output_kind
        require(kind in descriptor.compatibility.task_outputs, "Undeclared model output")
        if kind in ("point", "probability"):
            require(finite(row.value) and not row.quantiles, "Invalid scalar prediction")
            if kind == "probability":
                require(0 <= row.value <= 1, "Probability out of bounds")
        else:
            ordered = sorted(row.quantiles.items())
            require(row.value is None and bool(ordered)
                    and all(finite(q) and 0 < q < 1 and finite(v) for q, v in ordered)
                    and all(a[1] <= b[1] for a, b in zip(ordered, ordered[1:])), "Invalid quantile prediction")
    require(actual_assets == set(inference.target_ends), "Prediction asset cohort mismatch")


def strategy_contract(descriptor, strategy, context):
    descriptor_contract(descriptor, strategy)
    result = strategy.signal(context)
    require(result == strategy.signal(context), "Signals are not deterministic")
    require(bool(result), "Fixture produced no signals")
    assets = {row.asset for row in context.features.rows}
    seen = set()
    for signal in result:
        require(signal.asset in assets and signal.asset not in seen, "Invalid or duplicate signal asset")
        seen.add(signal.asset)
        require(signal.decision_at == context.decision_at, "Signal decision index mismatch")
        require(finite(signal.target_weight), "Invalid signal weight")
        if "long-cash" in descriptor.manifest.capabilities:
            require(0 <= signal.target_weight <= 1, "Long/cash signal outside bounds")


def evaluator_contract(descriptor, evaluator, context):
    descriptor_contract(descriptor, evaluator)
    result = evaluator.evaluate(context)
    require(result == evaluator.evaluate(context), "Metrics are not deterministic")
    declared = dict(descriptor.compatibility.metrics)
    require(result.values.keys() == declared.keys(), "Metric schema mismatch")
    require(all(finite(value) for value in result.values.values()), "Nonfinite metric")
    metadata = evaluator.metadata.metrics
    require({metric.name: metric.direction for metric in metadata} == declared, "Metric metadata mismatch")
    require(all(metric.unit and metric.minimum_samples >= 1 and metric.missing_policy
                for metric in metadata), "Missing metric assumptions")
