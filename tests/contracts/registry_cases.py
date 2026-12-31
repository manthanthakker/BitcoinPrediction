"""Metadata-only, standard-library registry tests."""

from dataclasses import replace
import json
import sys
import unittest
from unittest.mock import patch

from finthesis.core.catalog import BUILTIN_CATALOG, builtin_registry
from finthesis.core.contracts import ComponentManifest
from finthesis.core.registry import ComponentDescriptor, Parameter, Registry, ResourceHints


def descriptor(id="test/example", **kwargs):
    return ComponentDescriptor(ComponentManifest(
        id, "feature", "0.1.0", "A deliberately unavailable plugin", "MIT",
        capabilities=("point-in-time",), dependencies=("optional-example==1.0.0",),
    ), "this_module_does_not_exist:Example", **kwargs)


class RegistryTests(unittest.TestCase):
    def test_builtin_catalog_all_families_deterministic_and_no_plugin_import(self):
        before = {name for name in sys.modules if name.startswith("finthesis.components")}
        registry = builtin_registry()
        discovered = registry.discover()
        self.assertEqual(len(discovered), len(BUILTIN_CATALOG))
        self.assertEqual({item["family"] for item in discovered},
                         {"dataset", "feature", "task", "model", "strategy", "evaluator"})
        self.assertEqual([item["id"] for item in discovered],
                         sorted(item["id"] for item in discovered))
        self.assertEqual(discovered, Registry(reversed(BUILTIN_CATALOG)).discover())
        self.assertEqual(len(registry.discover(family="feature")), 6)
        self.assertEqual(registry.inspect("reference/sma-long-cash")["entry_point"],
                         "finthesis.components.strategies.reference:SMALongCash")
        self.assertEqual({name for name in sys.modules if name.startswith("finthesis.components")},
                         before)
        self.assertNotIn("sklearn", sys.modules)
        self.assertNotIn("pandas", sys.modules)
        json.dumps(discovered, allow_nan=False)

    def test_custom_registration_never_imports_executable_code(self):
        with patch("builtins.__import__", side_effect=AssertionError("Unexpected import")):
            registry = Registry((descriptor(),))
            self.assertEqual(registry.inspect("test/example")["entry_point"],
                             "this_module_does_not_exist:Example")
            self.assertEqual(len(registry.discover()), 1)
        self.assertNotIn("this_module_does_not_exist", sys.modules)

    def test_lookup_mismatch_unknown_and_duplicate_id(self):
        entry = descriptor()
        registry = Registry((entry,))
        self.assertIs(registry.lookup("test/example", family="feature", version="0.1.0"), entry)
        for kwargs in ({"family": "model"}, {"version": "0.2.0"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(LookupError):
                registry.lookup("test/example", **kwargs)
        with self.assertRaises(LookupError):
            registry.lookup("test/unknown")
        with self.assertRaises(ValueError):
            registry.discover(family="unknown")
        for duplicate in (entry, replace(entry, manifest=replace(entry.manifest, version="0.2.0")),
                          replace(entry, manifest=replace(entry.manifest, family="model"))):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(ValueError, "Duplicate"):
                registry.register(duplicate)
        self.assertEqual(len(registry.discover()), 1)

    def test_metadata_validation_and_backwards_compatible_manifest(self):
        entry = descriptor()
        manifest = entry.manifest
        # The pre-registry ComponentManifest shape is unchanged; registration
        # enforces the stricter catalog boundary.
        for kwargs in ({"id": "not-namespaced"}, {"id": "Test/example"},
                       {"version": "1.0"}, {"version": "01.1.1"},
                       {"family": "bad"}, {"description": ""},
                       {"license": ""}, {"license": "NOASSERTION"}, {"license": "a b"},
                       {"capabilities": ("",)}, {"dependencies": ("a", "a")},
                       {"network_required": "false"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(entry, manifest=replace(manifest, **kwargs))
        for kwargs in ({"contract_version": 2}, {"contract_version": True},
                       {"entry_point": "bad; execute()"}, {"entry_point": "module.attr"},
                       {"parameters": (Parameter("a", "string"), Parameter("a", "string"))}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(entry, **kwargs)

    def test_exact_ascii_semver_and_prerelease_rules(self):
        entry = descriptor()
        for version in ("1.0.0-01", "1.0.0-alpha.00", "1.0.1١", "1.0.0-alpha.١",
                        "1.0.0+٠", "01.0.0", "1.0.0-", "1.0.0+"):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "semantic version"):
                replace(entry, manifest=replace(entry.manifest, version=version))
        for version in ("0.0.0", "1.0.0-0", "1.0.0-alpha.1", "1.0.0-01a",
                        "1.0.0+01", "1.0.0-rc.2+008"):
            with self.subTest(version=version):
                current = replace(entry, manifest=replace(entry.manifest, version=version))
                self.assertEqual(Registry((current,)).lookup("test/example", version=version), current)

    def test_schema_defaults_requirements_resource_scope_and_detached_payload(self):
        params = [Parameter("window", "integer", default=20, minimum=1),
                  Parameter("path", "string", required=True)]
        optional = ["optional-engine"]
        entry = descriptor(parameters=params, optional_dependencies=optional,
                           resources=ResourceHints(gpus=1, memory_mb=128, local_files_required=True))
        params.clear()
        optional.clear()
        registry = Registry((entry,))
        payload = registry.inspect("test/example")
        self.assertEqual(payload["parameters"]["required"], ["path"])
        self.assertEqual(payload["parameters"]["properties"]["window"],
                         {"type": "integer", "minimum": 1, "default": 20})
        self.assertEqual(payload["optional_dependencies"], ["optional-engine"])
        self.assertTrue(payload["resources"]["local_files_required"])
        self.assertEqual(payload["resources"]["gpus"], 1)
        payload["parameters"]["properties"]["window"]["default"] = 500
        payload["dependencies"].clear()
        self.assertEqual(registry.inspect("test/example")["parameters"]["properties"]["window"]
                         ["default"], 20)
        self.assertEqual(registry.inspect("test/example")["dependencies"],
                         ["optional-example==1.0.0"])
        for args in ({"type": "integer", "default": True}, {"type": "integer", "default": 0, "minimum": 1},
                     {"type": "array", "item_type": "object"}, {"type": "string", "minimum": 1},
                     {"type": "number", "minimum": 1, "exclusive_maximum": 1},
                     {"type": "number", "default": float("nan")}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Parameter("test", **args)

    def test_builtin_registry_instances_independent_and_stub_not_registered(self):
        a, b = builtin_registry(), builtin_registry()
        a.register(descriptor())
        self.assertEqual(len(a.discover()), len(b.discover()) + 1)
        with self.assertRaises(LookupError):
            b.lookup("example/dataset")


if __name__ == "__main__":
    unittest.main()
