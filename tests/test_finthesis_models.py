"""Run dependency-free baselines and the optional pinned forest test suite."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisModelsTest(unittest.TestCase):
    def test_model_suites(self):
        root = Path(__file__).resolve().parents[1]
        env = {**os.environ, "PYTHONPATH": str(root / "src")}
        for args in (
            ["-S", "-m", "unittest", "-v", "tests.contracts.baseline_model_cases.BaselineTests"],
            ["-m", "unittest", "-v", "tests.contracts.baseline_model_cases.ForestTests"],
        ):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, *args], cwd=root, env=env, capture_output=True,
                    text=True, timeout=60, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
