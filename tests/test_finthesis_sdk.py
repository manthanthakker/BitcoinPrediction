"""Public SDK full workflow regression; no optional ML dependencies or network."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

class FinthesisSDKTest(unittest.TestCase):
    def test_executable_local_sdk(self):
        root=Path(__file__).resolve().parents[1]
        result=subprocess.run([sys.executable,"-S","-m","unittest","-v",
                               "tests.contracts.backtest_runtime_cases","tests.contracts.sdk_cases"],
                              cwd=root,env={**os.environ,"PYTHONPATH":str(root/"src")},
                              capture_output=True,text=True,timeout=240,check=False)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
