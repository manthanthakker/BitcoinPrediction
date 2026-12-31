"""Run artifact/provenance conformance offline using standard-library-only inputs."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisArtifactTest(unittest.TestCase):
    def test_offline_artifact_suite(self):
        root=Path(__file__).resolve().parents[1]
        result=subprocess.run(
            [sys.executable,"-S","-m","unittest","-v","tests.contracts.artifact_cases"],
            cwd=root,env={**os.environ,"PYTHONPATH":str(root/"src")},
            capture_output=True,text=True,timeout=30,check=False,
        )
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
