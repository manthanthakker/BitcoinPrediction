"""Offline public benchmark publication preparation contract."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from examples.benchmark_catalog.audit import audit, audit_path
from examples.benchmark_catalog.run import build_catalog


class BenchmarkCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = json.loads((ROOT / "docs/finthesis/benchmark_catalog.json").read_text())
        cls.actual = build_catalog()

    def test_synthetic_evidence_and_reproducibility(self):
        self.assertEqual(self.frozen["schema_version"], 1)
        self.assertEqual(self.frozen["source_sha256"], self.actual["source_sha256"])
        self.assertEqual([card["id"] for card in self.frozen["cards"]],
                         [card["id"] for card in self.actual["cards"]])
        for frozen, actual in zip(self.frozen["cards"], self.actual["cards"]):
            self.assertIn("synthetic", frozen["data_status"])
            self.assertEqual(frozen["cohort"], actual["cohort"])
            self.assertEqual(frozen["baselines"], actual["baselines"])
            self.assertEqual(frozen["uncertainty"]["status"], "not_estimated")
            self.assertTrue(frozen["limitations"])
            self.assertEqual(set(frozen["evidence_sha256"]), set(actual["evidence_sha256"]))
            self.assertTrue(all(len(value) == 64 for value in frozen["evidence_sha256"].values()))
            for arm, metrics in frozen["results"].items():
                for name, value in metrics.items():
                    # Allow platform-level floating point variation, not material result changes.
                    self.assertAlmostEqual(value, actual["results"][arm][name], places=9)

        qqq, forecast, pilot = self.actual["cards"]
        self.assertEqual(qqq["cohort"]["valuation_periods"], 16)
        self.assertAlmostEqual(qqq["results"]["SMA 150"]["total_return"], -0.09288009)
        self.assertAlmostEqual(qqq["results"]["Buy and hold"]["total_return"], 0.17846946)
        self.assertEqual(forecast["cohort"]["count"], 3)
        self.assertAlmostEqual(forecast["results"]["finthesis/persistence"]["mae"], 0.008584165367)
        self.assertAlmostEqual(forecast["results"]["finthesis/historical-mean"]["mae"], 0.000852316966)
        self.assertEqual(pilot["cohort"], {"count": 7, "matched": True})
        self.assertEqual(pilot["results"]["technical/sma"], pilot["results"]["pilot/window-mean"])
        self.assertEqual(pilot["evidence_sha256"]["baseline_metrics"], pilot["evidence_sha256"]["candidate_metrics"])

    def test_release_gate_is_not_approval(self):
        gate = json.loads((ROOT / "docs/finthesis/release_gate.json").read_text())
        self.assertEqual(gate["status"], "blocked_pending_separate_owner_approval")
        self.assertEqual(gate["working_identifier"]["status"], "material_name_collision_not_cleared")
        self.assertTrue(any(item["id"] == "approval" and item["status"] == "pending"
                            for item in gate["publication_checklist"]))
        self.assertEqual(len(gate["working_identifier"]["known_existing_uses"]), 3)


class AuditTests(unittest.TestCase):
    def test_tracked_public_files(self):
        # CI executes from git archive, so construct an independent checkout
        # and verify that only tracked files are considered.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "readme.md").write_text("Synthetic demo only")
            (root / "report.ipynb").write_text("{}")
            (root / ".env").write_text("ignored, not an audit target")
            subprocess.run(["git", "add", "readme.md", "report.ipynb"], cwd=root, check=True)
            report = audit(root)
            self.assertEqual(report["findings"], [])
            self.assertEqual(report["tracked_file_count"], 2)
            self.assertEqual(report["manual_review"], [
                {"path": "report.ipynb", "categories": ["historical_report_or_notebook_review"]},
            ])
            subprocess.run(["git", "add", "-f", ".env"], cwd=root, check=True)
            flagged = audit(root)
            self.assertEqual(flagged["findings"], [{"path": ".env", "categories": ["credential_file_path"]}])

    def test_audit_without_own_git_metadata_fails_closed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            archive = root / "archive"
            archive.mkdir()
            (archive / "source.py").write_text("synthetic example")
            # A nested archive must not accidentally inherit the enclosing index.
            with self.assertRaisesRegex(RuntimeError, "root of the intended Git checkout"):
                audit(archive)
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "readable Git checkout"):
                audit(Path(folder))

    def test_audit_never_returns_secret_values(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            token = "gh" + "p_" + "A" * 36
            (root / "sample.py").write_text("token = " + repr(token))
            (root / "weights.safetensors").write_bytes(b"dummy")
            (root / "snapshot.csv").write_text("synthetic,unreviewed\n")
            self.assertEqual(audit_path("sample.py", root)[0], ["github_token"])
            self.assertEqual(audit_path("weights.safetensors", root)[0], ["model_weight_or_checkpoint_path"])
            self.assertEqual(audit_path("snapshot.csv", root)[0], ["unreviewed_data_path"])
            (root / "alias").symlink_to(root / "sample.py")
            self.assertEqual(audit_path("alias", root)[0], ["not_regular_tracked_file"])
            self.assertNotIn(token, str(audit_path("sample.py", root)))
