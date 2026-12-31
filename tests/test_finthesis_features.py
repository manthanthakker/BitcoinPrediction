"""Run technical indicator conformance with canonical src imports and no site packages."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisFeaturesTest(unittest.TestCase):
    def test_offline_stdlib_technical_suite(self):
        root = Path(__file__).resolve().parents[1]
        environment = {**os.environ, "PYTHONPATH": str(root / "src")}
        result = subprocess.run(
            [sys.executable, "-S", "-m", "unittest", "-v", "tests.contracts.technical_feature_cases"],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
