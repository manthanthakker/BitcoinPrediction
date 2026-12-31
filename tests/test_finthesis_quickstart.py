"""Dependency-free source quickstart; wheel smoke runs in separate CI job."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys
import unittest


class QuickstartTest(unittest.TestCase):
    def test_offline_workflows(self):
        root=Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as folder:
            for workflow,count in (("backtest",7),("forecast",3)):
                dest=Path(folder)/workflow
                result=subprocess.run([sys.executable,"-S","-m","finthesis.quickstart",workflow,"--output-dir",str(dest)],
                                      cwd=root,env={**os.environ,"PYTHONPATH":str(root/"src")},
                                      capture_output=True,text=True,timeout=90,check=False)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                report=json.loads(result.stdout)
                self.assertEqual(report,json.loads((dest/"summary.json").read_text()))
                self.assertEqual(report["cohort_count"],count)
                self.assertFalse(report["declared_budget"]["network"])
                self.assertEqual(report["declared_budget"]["max_cost_cents"],0)
