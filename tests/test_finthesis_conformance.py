"""Run the complete reference kit and dependency-free import checks."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisConformanceTest(unittest.TestCase):
    def test_reference_kit(self):
        root = Path(__file__).resolve().parents[1]
        env = {**os.environ, "PYTHONPATH": str(root / "src")}
        for args in (
            ["-S", "-m", "unittest", "-v", "tests.contracts.dependency_cases"],
            ["-m", "unittest", "-v", "tests.contracts.conformance_cases"],
        ):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, *args], cwd=root, env=env,
                                        capture_output=True, text=True, timeout=90, check=False)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
