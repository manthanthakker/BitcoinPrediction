"""Offline public benchmark publication preparation contract."""
import json
from pathlib import Path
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
        report = audit(ROOT)
        self.assertEqual(report["findings"], [])
        self.assertGreater(report["tracked_file_count"], 0)
        self.assertTrue(report["manual_review"])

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
