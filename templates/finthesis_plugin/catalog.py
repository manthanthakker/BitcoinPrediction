"""Explicitly register copied scaffolds, without altering the built-in catalog."""
from . import dataset,feature,task,model,strategy,evaluator
from finthesis.core.catalog import builtin_registry

DESCRIPTORS=tuple(module.DESCRIPTOR for module in (dataset,feature,task,model,strategy,evaluator))


def local_registry():
    registry=builtin_registry()
    for descriptor in DESCRIPTORS:
        registry.register(descriptor)
    return registry
