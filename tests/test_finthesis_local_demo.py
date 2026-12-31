"""Offline launcher and actual local HTTP interaction; no external services."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from setup_demo import clean_env, prepare, safe_directory
from examples.local_demo.server import DemoServer, DemoState


class LauncherTests(unittest.TestCase):
    def test_default_isolated_interpreter_and_no_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "ALPACA_API_KEY": "test-only"}):
                executable, lab, env = prepare(root, with_mcp=False, wheelhouse=None)
            self.assertTrue(executable.is_file())
            self.assertEqual(lab, root / ".cache" / "finthesis-demo")
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("ALPACA_API_KEY", env)
            result = subprocess.run([str(executable), "-I", "-c",
                                     "import sys, importlib.util; assert sys.prefix != sys.base_prefix; assert importlib.util.find_spec('pip') is None"],
                                    env=env, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(prepare(root, with_mcp=False, wheelhouse=None)[0], executable)

    def test_refuses_symlinked_workspace(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as elsewhere:
            root = Path(directory)
            try:
                (root / ".cache").symlink_to(elsewhere, target_is_directory=True)
            except OSError:
                self.skipTest("Symlinks unavailable")
            with self.assertRaisesRegex(RuntimeError, "Unsafe demo directory"):
                safe_directory(root, ".cache")


class DemoHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state = DemoState(Path(self.temp.name))
        self.server = DemoServer(0, self.state)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()

    def tearDown(self):
        self.state.close()
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(timeout=5)
        deadline = time.monotonic() + 5
        while any(job.status == "running" for job in self.state.jobs.values()) and time.monotonic() < deadline:
            time.sleep(.05)
        self.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            connection.close()

    def post(self, payload, *, headers=None, raw=False):
        base = {"Content-Type": "application/json", "Origin": self.server.origin,
                "X-Demo-Token": self.state.token}
        base.update(headers or {})
        return self.request("POST", "/api/run", payload if raw else json.dumps(payload), base)

    def wait(self, job_id, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            code, body, _ = self.request("GET", "/api/status")
            self.assertEqual(code, 200)
            job = next(job for job in json.loads(body)["jobs"] if job["id"] == job_id)
            if job["status"] != "running":
                return job
            time.sleep(.1)
        self.fail("Synthetic run did not complete")

    def test_real_backtest_and_forecast(self):
        status, body, headers = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"From hypothesis", body)
        self.assertIn(self.state.token.encode(), body)
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        for path in ("/style.css", "/app.js"):
            self.assertEqual(self.request("GET", path)[0], 200)
        catalog = json.loads(self.request("GET", "/api/catalog")[1])
        self.assertGreaterEqual(len(catalog["components"]), 20)
        for workflow, expected, key in (("backtest", 7, "run_id"), ("forecast", 3, "evaluation_run_id")):
            status, body, _ = self.post({"workflow": workflow})
            self.assertEqual(status, 202)
            job = self.wait(json.loads(body)["id"])
            self.assertEqual(job["status"], "succeeded", job)
            self.assertEqual(job["result"]["cohort_count"], expected)
            self.assertFalse(job["result"]["declared_budget"]["network"])
            status, dashboard, _ = self.request("GET", job["dashboard"])
            self.assertEqual(status, 200)
            self.assertIn(job["result"][key].encode(), dashboard)
            self.assertIn(b"verified_terminal", dashboard)

    def test_mutation_security_and_optional_mcp(self):
        self.assertEqual(self.request("GET", "/", headers={"Host": "evil.invalid"})[0], 403)
        self.assertEqual(self.request("GET", "/api/run")[0], 404)
        self.assertEqual(self.post({"workflow": "forecast"}, headers={"Origin": "https://evil.invalid"})[0], 403)
        self.assertEqual(self.post({"workflow": "forecast"}, headers={"X-Demo-Token": "bad"})[0], 403)
        self.assertEqual(self.post({"workflow": "forecast"}, headers={"X-Demo-Token": "é"})[0], 403)
        self.assertEqual(self.post({"workflow": "forecast"}, headers={"Content-Type": "text/plain"})[0], 400)
        self.assertEqual(self.post({"workflow": "shell"})[0], 400)
        self.assertEqual(self.post({"workflow": "forecast", "path": "/tmp"})[0], 400)
        self.assertEqual(self.post('{"workflow":"forecast","workflow":"backtest"}', raw=True)[0], 400)
        self.assertEqual(self.post(b"\xff", raw=True)[0], 400)
        self.assertEqual(self.post('x' * 257, raw=True)[0], 400)
        self.assertEqual(self.post({"workflow": "agent"})[0], 409)
        self.assertEqual(json.loads(self.request("GET", "/api/mcp-config")[1]), {"config": None})
        self.assertEqual(self.request("GET", "/dashboard/../../secret")[0], 404)
        self.assertEqual(self.state.summary()["jobs"], [])

    def test_concurrency_and_session_limit(self):
        # Hold execution in-process to exercise the exact one-job admission guard.
        event = threading.Event()
        with patch.object(self.state, "_execute", side_effect=lambda *_: event.wait(2)):
            status, _, _ = self.post({"workflow": "forecast"})
            self.assertEqual(status, 202)
            self.assertEqual(self.post({"workflow": "backtest"})[0], 409)
            event.set()
        from examples.local_demo.server import Job, MAX_RUNS
        with self.state.lock:
            self.state.jobs = {str(i): Job("forecast", status="succeeded") for i in range(MAX_RUNS)}
        self.assertEqual(self.post({"workflow": "backtest"})[0], 429)


if __name__ == "__main__":
    unittest.main()
