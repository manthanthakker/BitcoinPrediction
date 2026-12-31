"""Run PIT/train/infer integration using the dependency-free reference model."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisTrainInferTest(unittest.TestCase):
    def test_offline_checkpoint_pipeline(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "-S", "-m", "unittest", "-v", "tests.contracts.train_infer_cases"],
                                cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
                                capture_output=True, text=True, timeout=90, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
