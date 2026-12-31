"""Execute every actual notebook code cell offline; verify saved evidence.

Jupyter is optional; these notebooks are plain Python cells. CI deliberately
uses the same stdlib interpreter and SDK as the local researcher.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOKS=ROOT/"examples/notebooks"


class NotebookTest(unittest.TestCase):
    def run_notebook(self,name):
        with TemporaryDirectory() as root:
            notebook=json.loads((NOTEBOOKS/name).read_text())
            self.assertEqual(notebook["nbformat"],4)
            cells=[cell for cell in notebook["cells"] if cell["cell_type"]=="code"]
            self.assertTrue(cells)
            script="\n".join("".join(cell["source"]) for cell in cells)
            result=subprocess.run([sys.executable,"-S","-c",script],cwd=ROOT,
                env={**os.environ,"PYTHONPATH":str(ROOT/"src"),"FINTHESIS_NOTEBOOK_WORKSPACE":root},
                capture_output=True,text=True,timeout=180,check=False)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            folder=Path(root)/("custom-model-evidence" if name.startswith("01") else "ablation-evidence")
            comparison=json.loads((folder/"comparison.json").read_text())
            self.assertEqual(len(comparison["cohort"]),15)
            self.assertEqual(comparison["evidence_kind"],"forecast")
            self.assertIn("svg",ElementTree.parse(folder/"comparison.svg").getroot().tag)
            if name.startswith("02"):
                hypothesis=json.loads((folder/"hypothesis.json").read_text())
                self.assertEqual(hypothesis["outcome"],"not_supported")
                self.assertEqual([row["arm"]["role"] for row in hypothesis["arms"]],
                                 ["baseline","candidate","ablation"])
                self.assertLess(hypothesis["arms"][1]["improvement"],0)
                self.assertEqual(hypothesis["arms"][1]["matched_count"],15)
                self.assertTrue(hypothesis["arms"][1]["paired_report"]["digest"])
            else:
                self.assertEqual(len(comparison["arms"]),2)
                self.assertLess(next(row["improvement"] for row in comparison["deltas"] if row["metric"]=="mae"),0)

    def test_custom_model_notebook(self):
        self.run_notebook("01_custom_data_model.ipynb")

    def test_hypothesis_ablation_notebook(self):
        self.run_notebook("02_preregister_feature_ablation.ipynb")
