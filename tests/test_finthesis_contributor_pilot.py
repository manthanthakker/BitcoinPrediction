"""Contract and integration checks for the independent synthetic rehearsal."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
PILOT=ROOT/"examples/contributor_pilot"
spec=importlib.util.spec_from_file_location("contributor_pilot_runner",PILOT/"run.py")
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class ContributorPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            env={**os.environ,"PYTHONPATH":str(ROOT/"src")}
            cls.author=json.loads(subprocess.check_output(
                [sys.executable,str(PILOT/"worker.py"),"author",str(Path(folder)/"author")],
                env=env,cwd=folder,text=True,timeout=30))

    def test_fixed_seven_period_equivalence(self):
        metrics=self.author["evidence"]["metrics"]
        self.assertEqual([item["cohort"] for item in metrics],[7,7])
        self.assertEqual(metrics[0]["digest"],metrics[1]["digest"])
        self.assertEqual(metrics[0]["values"]["total_return"],0.046425023999999926)
        self.assertEqual(self.author["discovery"],["sdk","cli","dashboard"])

    def test_mcp_fallback_cannot_qualify(self):
        reviewer=deepcopy(self.author)
        self.assertEqual([row.field for row in pilot.compare(self.author,reviewer)],["mcp"])
        reviewer.update(transport="mcp-stdio",discovery=["sdk","cli","dashboard","mcp"])
        self.assertEqual(pilot.compare(self.author,reviewer),[])
        reviewer["evidence"]["plan_sha256"]="wrong"
        self.assertTrue(any(row.field=="plan_sha256" for row in pilot.compare(self.author,reviewer)))

    def test_missing_provenance_cannot_qualify(self):
        altered=deepcopy(self.author)
        altered["evidence"]["datasets"][0]["source_sha256"]=""
        self.assertTrue(any("Missing dataset provenance" in row.reason for row in pilot.compare(altered,altered)))
        del altered["evidence"]["inputs"]
        self.assertTrue(any("Incomplete evidence" in row.reason for row in pilot.compare(altered,altered)))

    def test_committed_historical_evidence(self):
        report=json.loads((PILOT/"reproduction_report.json").read_text())
        self.assertTrue(report["qualified"])
        self.assertEqual(report["discrepancies"],[])
        self.assertEqual(pilot.compare(report["author"],report["reviewer"]),[])
        self.assertEqual(report["author"]["evidence"]["metrics"],self.author["evidence"]["metrics"])
        for name in ("worker.py","window_mean.py"):
            self.assertEqual(report["frozen_inputs"][name],pilot.digest((PILOT/name).read_bytes()))

    def test_frozen_byte_mutation_detected(self):
        with TemporaryDirectory() as folder:
            file=Path(folder)/"fixture.py"
            file.write_bytes(b"before")
            frozen={file:pilot.digest(file.read_bytes())}
            pilot.verify_frozen(frozen)
            file.write_bytes(b"after")
            with self.assertRaisesRegex(ValueError,"Frozen input changed"):
                pilot.verify_frozen(frozen)


if __name__=="__main__":
    unittest.main()
