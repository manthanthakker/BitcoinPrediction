"""Run lightweight Bolt contract suite; optional real runtime only on explicit opt-in."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisBoltAdapterTest(unittest.TestCase):
    def test_bolt_contracts(self):
        root=Path(__file__).resolve().parents[1]
        # The actual backend is separately opt-in because it requires optional packages.
        command=[sys.executable]
        if not os.environ.get("FINTHESIS_BOLT_CHECKPOINT"):
            command.append("-S")
        result=subprocess.run([*command,"-m","unittest","-v","tests.contracts.bolt_adapter_cases"],
                              cwd=root,env={**os.environ,"PYTHONPATH":str(root/"src")},
                              capture_output=True,text=True,timeout=120,check=False)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
