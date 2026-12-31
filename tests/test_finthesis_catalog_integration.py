"""Explicit CI drift check: every catalog reference exists after M1 integration.

Unlike discovery, this test intentionally imports reviewed built-in modules.
No instance is constructed; optional datasets/models remain lazy.
"""

import importlib
import inspect
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finthesis.core.catalog import BUILTIN_CATALOG


class CatalogIntegrationTest(unittest.TestCase):
    def test_builtin_descriptor_matches_implementation(self):
        for entry in BUILTIN_CATALOG:
            with self.subTest(id=entry.manifest.id):
                module_name, class_name = entry.entry_point.split(":")
                module = importlib.import_module(module_name)
                cls = getattr(module, class_name)
                self.assertTrue(inspect.isclass(cls))
                # SyntheticBars has no separately exposed manifest in M1;
                # its fixture ID is set in the constructor. All other M1
                # components expose a class or module manifest.
                manifest = getattr(cls, "manifest", getattr(module, "MANIFEST", None))
                if entry.manifest.id != "finthesis/synthetic-bars":
                    self.assertEqual(entry.manifest, manifest)
                signature = inspect.signature(cls)
                parameters = {p.name: p for p in entry.parameters}
                for name, arg in signature.parameters.items():
                    if arg.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL):
                        continue
                    if arg.default is inspect.Parameter.empty:
                        self.assertTrue(parameters[name].required)
                    elif name in parameters and isinstance(arg.default, (str, int, float, bool)):
                        self.assertEqual(parameters[name].default, arg.default)
