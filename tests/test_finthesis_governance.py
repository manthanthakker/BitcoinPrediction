"""Simulated PRs and a fail-closed structural gate."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.review_gate import review_route, validate

COMPONENT = "src/finthesis/components/features/example.py"
CORE = "src/finthesis/engine/executor.py"
CATALOG = "src/finthesis/core/catalog.py"


def body(route, compatibility="additive", extra=""):
    return f"""Review route: {route}
Owner: contributor
Scope: One focused feature
Tests: python -m unittest tests.test_finthesis_features
Rights: MIT code and synthetic fixtures only
Compatibility: {compatibility}
{extra}"""


class GovernanceTests(unittest.TestCase):
    def test_component_route(self):
        paths = [COMPONENT, "tests/test_finthesis_features.py", "docs/example.md"]
        self.assertEqual(review_route(paths), "component")
        self.assertFalse(validate(paths, body("component")))

    def test_core_and_integration(self):
        for paths, route in (([COMPONENT, CORE], "core"), ([COMPONENT, CATALOG], "integration"),
                             ([COMPONENT, "src/finthesis/components/models/example.py"], "integration"),
                             ([".github/workflows/research-ci.yml"], "core"), (["requirements.txt"], "core"),
                             (["new_unknown_file.py"], "core"), (["CONTRIBUTING.md"], "core")):
            with self.subTest(paths=paths):
                self.assertEqual(review_route(paths), route)
                self.assertTrue(validate(paths, body("component")))
                self.assertTrue(validate(paths, body(route)))
                self.assertFalse(validate(paths, body(route, extra="RFC: Design decision 123")))

    def test_breaking_requires_migration(self):
        paths = [CORE]
        self.assertTrue(validate(paths, body("core", "breaking", "RFC: Decision 123")))
        self.assertTrue(validate(paths, body("core", "breaking", "RFC: Decision 123\nMigration: TBD")))
        self.assertFalse(validate(paths, body("core", "breaking", "RFC: Decision 123\nMigration: Convert version 1 manifests, test both readers")))
        self.assertTrue(validate([COMPONENT], body("component", "breaking")))

    def test_docs_and_metadata(self):
        self.assertFalse(validate(["README.md", "docs/example.md"], body("docs", "n/a")))
        self.assertTrue(validate([COMPONENT], body("component", "n/a")))
        self.assertTrue(validate([COMPONENT], body("component", extra="Owner: someone else")))
        self.assertTrue(validate([COMPONENT], body("component").replace("Owner: contributor", "Owner: TBD")))
        self.assertTrue(validate([COMPONENT], ""))

    def test_malformed_path_rejected(self):
        for path in ("/tmp/file", "../foo", "src//file", "src/./file", "src/line\nfile", "src\\file"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                review_route([path])

    def test_cli_does_not_echo_untrusted_body(self):
        with tempfile.TemporaryDirectory() as folder:
            request = Path(folder) / "request.json"
            script = Path(__file__).resolve().parents[1] / "scripts/review_gate.py"
            request.write_text(json.dumps({"paths": [CORE], "body": "::error::untrusted text"}))
            result = subprocess.run([sys.executable, "-I", "-S", script, request], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("untrusted text", result.stdout + result.stderr)
            request.write_text(json.dumps({"paths": [COMPONENT], "body": body("component")}))
            self.assertEqual(subprocess.run([sys.executable, "-I", "-S", script, request], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
