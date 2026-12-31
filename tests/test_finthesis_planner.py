"""Execute metadata-only compiler contract tests without site packages."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisPlannerTest(unittest.TestCase):
    def test_compiler_contracts(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-S", "-m", "unittest", "-v", "tests.contracts.planner_cases"],
            cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
