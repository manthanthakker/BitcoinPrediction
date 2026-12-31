"""Run copied plugin template contract checks without optional dependencies."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class ContributorTemplateTest(unittest.TestCase):
    def test_templates(self):
        root=Path(__file__).resolve().parents[1]
        result=subprocess.run([sys.executable,"-S","-m","unittest","-v","templates.finthesis_plugin.test_contract"],
                              cwd=root,env={**os.environ,"PYTHONPATH":str(root/"src")},
                              capture_output=True,text=True,timeout=30,check=False)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
