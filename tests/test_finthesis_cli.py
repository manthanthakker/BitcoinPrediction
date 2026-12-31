"""Offline CLI contracts and SDK parity in a stdlib subprocess."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisCLITest(unittest.TestCase):
    def test_cli_contracts(self):
        root=Path(__file__).resolve().parents[1]
        result=subprocess.run([sys.executable,"-S","-m","unittest","-v","tests.contracts.cli_cases"],
                              cwd=root,env={**os.environ,"PYTHONPATH":str(root/"src")},
                              capture_output=True,text=True,timeout=45,check=False)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
