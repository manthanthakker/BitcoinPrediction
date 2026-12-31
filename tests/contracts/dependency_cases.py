"""Verify offline discovery and optional dependency failures without site packages."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


class DependencyTests(unittest.TestCase):
    def test_catalog_does_not_import_components(self):
        from finthesis.core.catalog import builtin_registry, catalog_health
        from finthesis.core.contracts import ComponentManifest
        from finthesis.core.registry import ComponentDescriptor
        # The impossible entry point must never be loaded by discovery.
        registry = builtin_registry()
        registry.register(ComponentDescriptor(
            ComponentManifest("fake/unreviewed", "feature", "0.1.0", "Not executed", "MIT"),
            "uninstalled_arbitrary_module:Plugin",
        ))
        self.assertEqual(registry.inspect("fake/unreviewed")["entry_point"], "uninstalled_arbitrary_module:Plugin")
        self.assertTrue(all(entry["conformance"]["status"] == "untested" for entry in catalog_health(registry)))
        self.assertFalse(any(name.startswith("finthesis.components") for name in sys.modules))
        self.assertNotIn("uninstalled_arbitrary_module", sys.modules)
        self.assertNotIn("sklearn", sys.modules)
        self.assertNotIn("pandas", sys.modules)

    def test_reviewed_imports_and_graceful_missing_extras(self):
        # Explicit imports of reviewed fixture code; no descriptor loader.
        from tests.contracts.conformance_cases import rows, request
        from finthesis.components.datasets.local import FileBars
        from finthesis.components.models.random_forest import RandomForest
        from finthesis.components.tasks.returns import LogReturnTask, MANIFEST
        from finthesis.core.contracts import FeatureBatch, TaskRequest, TrainingContext
        self.assertNotIn("sklearn", sys.modules)
        self.assertNotIn("pandas", sys.modules)
        data = rows()
        task = LogReturnTask()
        req = TaskRequest(MANIFEST.id, 1, "utc_day", "utc_daily")
        context = TrainingContext(request().as_of, task.define(req), FeatureBatch(data),
                                  task.labels(req, data, request().as_of))
        with self.assertRaisesRegex(RuntimeError, "requires scikit-learn"):
            RandomForest(("close",)).fit(context)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.parquet"
            path.write_bytes(b"not decoded without dependencies")
            with self.assertRaisesRegex(RuntimeError, "Parquet requires pandas"):
                FileBars(path, source_revision="fixture", license="MIT", volume_unit="units", price_unit="USD")


if __name__ == "__main__":
    unittest.main()
