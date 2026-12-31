"""Declarative component registry and metadata-only discovery.

This module never imports a plugin, probes a vendor, installs a dependency,
or instantiates a component. Entry points are identifiers for a future trusted
runtime; a descriptor is not permission to execute, access files, or network.
One active version per namespaced ID is supported in this initial registry.
"""

from dataclasses import dataclass
from math import isfinite
import re
from typing import Iterable, Literal

from .contracts import ComponentFamily, ComponentManifest

CONTRACT_VERSION = 1
FAMILIES = frozenset(("dataset", "feature", "task", "model", "strategy", "evaluator"))
_ID = re.compile(r"[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)+")
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?")
_LICENSE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*")
_ENTRY = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", re.ASCII)
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ParameterType = Literal["string", "integer", "number", "boolean", "array", "object"]
Scalar = str | int | float | bool | None


def _exact_version(value: object) -> bool:
    match = _VERSION.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return False
    prerelease = (match.group("pre") or "").split(".")
    return not any(part.isdigit() and len(part) > 1 and part.startswith("0") for part in prerelease)



def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _token_list(values: tuple[str, ...], name: str) -> None:
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} must contain nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {name}")


@dataclass(frozen=True)
class Parameter:
    """A small JSON-Schema-compatible parameter declaration.

    Defaults are scalar by design. Complex objects are caller-supplied and
    interpreted by the component/runtime; discovery does not open a path or
    convert JSON into executable Python objects.
    """

    name: str
    type: ParameterType
    description: str = ""
    required: bool = False
    default: Scalar = None
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: float | None = None
    exclusive_maximum: float | None = None
    item_type: Literal["string", "integer", "number", "boolean"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ValueError("Invalid parameter name")
        if not isinstance(self.description, str):
            raise ValueError("Parameter description must be a string")
        if self.type not in ("string", "integer", "number", "boolean", "array", "object"):
            raise ValueError("Invalid parameter type")
        if type(self.required) is not bool:
            raise ValueError("required must be boolean")
        if self.required and self.default is not None:
            raise ValueError("Required parameter cannot also have a default")
        bounds = (self.minimum, self.maximum, self.exclusive_minimum, self.exclusive_maximum)
        if any(bound is not None for bound in bounds):
            if self.type not in ("integer", "number"):
                raise ValueError("Bounds require numeric parameter")
            if any(bound is not None and not _finite_number(bound)
                   for bound in bounds):
                raise ValueError("Expected finite numeric bounds")
            lows = [bound for bound in (self.minimum, self.exclusive_minimum) if bound is not None]
            highs = [bound for bound in (self.maximum, self.exclusive_maximum) if bound is not None]
            if lows and highs and (max(lows) > min(highs) or (
                max(lows) == min(highs) and (self.exclusive_minimum == max(lows)
                                            or self.exclusive_maximum == min(highs)))):
                raise ValueError("Parameter bounds are empty")
        if self.item_type is not None and (self.type != "array" or self.item_type not in (
            "string", "integer", "number", "boolean",
        )):
            raise ValueError("item_type requires an array and scalar item type")
        if self.default is not None:
            value = self.default
            actual = type(value)
            valid = {"string": actual is str, "integer": actual is int,
                     "number": actual in (int, float), "boolean": actual is bool,
                     "array": False, "object": False}[self.type]
            if not valid:
                raise ValueError("Default does not match parameter type")
            if actual in (int, float):
                if not _finite_number(value) or (
                    self.minimum is not None and value < self.minimum
                    or self.maximum is not None and value > self.maximum
                    or self.exclusive_minimum is not None and value <= self.exclusive_minimum
                    or self.exclusive_maximum is not None and value >= self.exclusive_maximum
                ):
                    raise ValueError("Default violates numeric bounds")

    def schema(self) -> dict[str, object]:
        result: dict[str, object] = {"type": self.type}
        if self.description:
            result["description"] = self.description
        for attr, key in (("minimum", "minimum"), ("maximum", "maximum"),
                          ("exclusive_minimum", "exclusiveMinimum"),
                          ("exclusive_maximum", "exclusiveMaximum"),
                          ("default", "default")):
            value = getattr(self, attr)
            if value is not None:
                result[key] = value
        if self.item_type is not None:
            result["items"] = {"type": self.item_type}
        return result


@dataclass(frozen=True)
class ResourceHints:
    """Declared resource hints only; unspecified memory is unknown, not zero."""

    cpu_cores: int = 1
    gpus: int = 0
    memory_mb: int | None = None
    local_files_required: bool = False

    def __post_init__(self) -> None:
        if type(self.cpu_cores) is not int or self.cpu_cores < 1:
            raise ValueError("cpu_cores must be positive integer")
        if type(self.gpus) is not int or self.gpus < 0:
            raise ValueError("gpus must be nonnegative integer")
        if self.memory_mb is not None and (
                type(self.memory_mb) is not int or self.memory_mb < 1):
            raise ValueError("memory_mb must be positive or unspecified")
        if type(self.local_files_required) is not bool:
            raise ValueError("local_files_required must be boolean")


@dataclass(frozen=True)
class ComponentDescriptor:
    """Manifest plus configuration and runtime compatibility metadata."""

    manifest: ComponentManifest
    entry_point: str
    parameters: tuple[Parameter, ...] = ()
    contract_version: int = CONTRACT_VERSION
    resources: ResourceHints = ResourceHints()
    optional_dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        m = self.manifest
        if not isinstance(m, ComponentManifest):
            raise ValueError("Expected ComponentManifest")
        if not isinstance(m.id, str) or not _ID.fullmatch(m.id):
            raise ValueError("Component ID must be namespaced lowercase tokens")
        if m.family not in FAMILIES:
            raise ValueError("Unknown component family")
        if not _exact_version(m.version):
            raise ValueError("Expected semantic version")
        if not isinstance(m.description, str) or not m.description.strip():
            raise ValueError("Description required")
        # This initial catalog checks a single SPDX-style identifier (or
        # LicenseRef). It neither verifies license validity against the SPDX
        # list nor asserts that a plugin or its data are legally redistributable.
        if (not isinstance(m.license, str) or not _LICENSE.fullmatch(m.license)
                or m.license.upper() in ("UNKNOWN", "NONE", "NOASSERTION")):
            raise ValueError("Explicit license identifier required")
        _token_list(m.capabilities, "capabilities")
        _token_list(m.dependencies, "dependencies")
        if type(m.network_required) is not bool:
            raise ValueError("network_required must be boolean")
        if type(self.contract_version) is not int or self.contract_version != CONTRACT_VERSION:
            raise ValueError("Incompatible component contract version")
        if not isinstance(self.entry_point, str) or not _ENTRY.fullmatch(self.entry_point):
            raise ValueError("Expected module:attribute entry point")
        if not isinstance(self.resources, ResourceHints):
            raise ValueError("Expected ResourceHints")
        optional = tuple(self.optional_dependencies)
        _token_list(optional, "optional dependencies")
        object.__setattr__(self, "optional_dependencies", optional)
        params = tuple(self.parameters)
        if any(not isinstance(param, Parameter) for param in params):
            raise ValueError("Expected parameter declarations")
        if len({param.name for param in params}) != len(params):
            raise ValueError("Duplicate parameter names")
        object.__setattr__(self, "parameters", tuple(sorted(params, key=lambda p: p.name)))

    def payload(self) -> dict[str, object]:
        """Return a detached, JSON-compatible inspection/discovery value."""
        m = self.manifest
        return {
            "id": m.id, "family": m.family, "version": m.version,
            "description": m.description, "license": m.license,
            "capabilities": sorted(m.capabilities), "dependencies": sorted(m.dependencies),
            "optional_dependencies": sorted(self.optional_dependencies),
            "network_required": m.network_required, "contract_version": self.contract_version,
            "entry_point": self.entry_point,
            "parameters": {"type": "object", "additionalProperties": False,
                           "properties": {p.name: p.schema() for p in self.parameters},
                           "required": [p.name for p in self.parameters if p.required]},
            "resources": {"cpu_cores": self.resources.cpu_cores, "gpus": self.resources.gpus,
                          "memory_mb": self.resources.memory_mb,
                          "local_files_required": self.resources.local_files_required},
        }


class Registry:
    """An explicit in-memory catalog; no filesystem scanning or auto-import."""

    def __init__(self, descriptors: Iterable[ComponentDescriptor] = ()) -> None:
        self._entries: dict[str, ComponentDescriptor] = {}
        for descriptor in descriptors:
            self.register(descriptor)

    def register(self, descriptor: ComponentDescriptor) -> None:
        if not isinstance(descriptor, ComponentDescriptor):
            raise ValueError("Expected ComponentDescriptor")
        key = descriptor.manifest.id
        if key in self._entries:
            raise ValueError(f"Duplicate component ID: {key}")
        self._entries[key] = descriptor

    def lookup(self, component_id: str, *, family: ComponentFamily | None = None,
               version: str | None = None) -> ComponentDescriptor:
        if family is not None and family not in FAMILIES:
            raise ValueError("Unknown component family")
        try:
            descriptor = self._entries[component_id]
        except KeyError as error:
            raise LookupError(f"Unknown component ID: {component_id}") from error
        if family is not None and descriptor.manifest.family != family:
            raise LookupError(f"Component family mismatch: {component_id}")
        if version is not None and descriptor.manifest.version != version:
            raise LookupError(f"Component version mismatch: {component_id}")
        return descriptor

    def discover(self, *, family: ComponentFamily | None = None) -> tuple[dict[str, object], ...]:
        if family is not None and family not in FAMILIES:
            raise ValueError("Unknown component family")
        return tuple(entry.payload() for _, entry in sorted(self._entries.items())
                     if family is None or entry.manifest.family == family)

    def inspect(self, component_id: str, *, family: ComponentFamily | None = None,
                version: str | None = None) -> dict[str, object]:
        return self.lookup(component_id, family=family, version=version).payload()
