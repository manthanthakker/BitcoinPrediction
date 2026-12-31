"""Offline Chronos contract tests; no optional dependencies or checkpoint downloads."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisChronosAdapterTest(unittest.TestCase):
    def test_mock_contracts(self):
        root=Path(__file__).resolve().parents[1]
        result=subprocess.run([sys.executable,"-S","-m","unittest","-v","tests.contracts.chronos_adapter_cases"],
                              cwd=root,env={**os.environ,"PYTHONPATH":str(root/"src")},
                              capture_output=True,text=True,timeout=90,check=False)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
