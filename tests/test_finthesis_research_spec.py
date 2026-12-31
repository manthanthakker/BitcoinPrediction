"""Execute public research-spec conformance without external dependencies."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class FinthesisResearchSpecTest(unittest.TestCase):
    def test_offline_schema_suite(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-S", "-m", "unittest", "-v", "tests.contracts.research_spec_cases"],
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(root / "src")},
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
