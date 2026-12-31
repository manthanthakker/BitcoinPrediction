"""Local-only synthetic demo UI; not a general-purpose research or HTTP API."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
import webbrowser

from finthesis.core.catalog import builtin_registry
from finthesis.experiences.dashboard.reader import DashboardReader
from finthesis.experiences.dashboard.render import render_html
from setup_demo import ROOT, MCP_VERSION, clean_env

ASSETS = Path(__file__).resolve().parent
MAX_RUNS = 12
ACTIONS = {"backtest", "forecast", "agent"}
ID = re.compile(r"[a-f0-9]{32}")


def mcp_ready() -> bool:
    try:
        return version("mcp") == MCP_VERSION
    except PackageNotFoundError:
        return False


@dataclass
class Job:
    workflow: str
    status: str = "running"
    result: dict | None = None
    dashboard: str | None = None

    def public(self, job_id: str) -> dict:
        return {"id": job_id, "workflow": self.workflow, "status": self.status,
                "result": self.result, "dashboard": f"/dashboard/{job_id}" if self.dashboard else None}


class DemoState:
    def __init__(self, root: Path, *, enable_mcp: bool = False):
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Demo root must be a real, existing directory")
        self.session = Path(tempfile.mkdtemp(prefix="session-", dir=root))
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.enable_mcp = enable_mcp and mcp_ready()
        self.active: subprocess.Popen | None = None
        self.closed = False

    def start(self, workflow: str) -> tuple[int, dict]:
        if workflow not in ACTIONS:
            return 400, {"error": "Unknown synthetic workflow"}
        if workflow == "agent" and not self.enable_mcp:
            return 409, {"error": "MCP is optional. Restart with --with-mcp to enable the deterministic reference client."}
        with self.lock:
            if self.closed:
                return 503, {"error": "Demo is shutting down"}
            if any(job.status == "running" for job in self.jobs.values()):
                return 409, {"error": "A demo is already running"}
            if len(self.jobs) >= MAX_RUNS:
                return 429, {"error": "Session run limit reached; restart the demo for a fresh workspace"}
            job_id = uuid.uuid4().hex
            job = Job(workflow)
            self.jobs[job_id] = job
            threading.Thread(target=self._execute, args=(job_id, job), daemon=True).start()
        return 202, job.public(job_id)

    def _execute(self, job_id: str, job: Job) -> None:
        dest = self.session / job_id
        if job.workflow == "agent":
            command = [sys.executable, "-m", "examples.agent_workflow.run", "--output-dir", str(dest),
                       "--accept-synthetic"]
            timeout = 195
        else:
            command = [sys.executable, "-m", "finthesis.quickstart", job.workflow, "--output-dir", str(dest)]
            timeout = 75
        result, dashboard, status = None, None, "failed"
        process = None
        try:
            with self.lock:
                if self.closed:
                    return
                process = subprocess.Popen(command, cwd=ROOT, env=clean_env(ROOT), text=True,
                                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                           start_new_session=os.name == "posix")
                self.active = process
            stdout, _ = process.communicate(timeout=timeout)
            if process.returncode or len(stdout) > 1_000_000:
                raise ValueError("Unexpected synthetic workflow response")
            result = json.loads(stdout)
            if not isinstance(result, dict):
                raise ValueError("Invalid synthetic workflow response")
            # Reading through the existing verified dashboard keeps artifacts and metrics canonical.
            workspace = dest / "workspace" if job.workflow == "agent" else dest
            run_id = result["evaluation_run_id"] if job.workflow == "forecast" else result["run_id"]
            snapshot = DashboardReader(workspace).snapshot(run_id=run_id)
            if snapshot["selected_run_id"] != run_id or snapshot["selected"]["status"] != "verified_terminal":
                raise ValueError("Run evidence did not verify")
            dashboard = render_html(snapshot)
            status = "succeeded"
        except subprocess.TimeoutExpired:
            if process:
                self._kill(process)
                process.communicate()
            status = "timed_out"
        except (ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError):
            pass
        finally:
            with self.lock:
                self.active = None
                job.result = result if status == "succeeded" else {"error": "Synthetic demo did not complete; retry or check setup."}
                job.dashboard = dashboard if status == "succeeded" else None
                job.status = status

    @staticmethod
    def _kill(process):
        try:
            if process.poll() is None:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
        except ProcessLookupError:
            pass

    def close(self):
        with self.lock:
            self.closed = True
            if self.active:
                self._kill(self.active)

    def summary(self):
        with self.lock:
            return {"mcp_enabled": self.enable_mcp, "max_runs": MAX_RUNS,
                    "jobs": [job.public(job_id) for job_id, job in self.jobs.items()]}

    def mcp_config(self):
        if not self.enable_mcp:
            return None
        root = self.session / "byo-agent"
        return {"mcpServers": {"finthesis-local": {
            "command": sys.executable,
            "args": ["-m", "finthesis.experiences.mcp", "--root", str(root),
                     "--synthetic-demo", "--enable-submit"],
            "env": {"PYTHONPATH": str(ROOT / "src"), "PYTHONNOUSERSITE": "1"},
        }}}


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, state: DemoState):
        self.state = state
        super().__init__(("127.0.0.1", port), Handler)

    @property
    def origin(self):
        return f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    server: DemoServer
    timeout = 5

    def log_message(self, *_):
        # Do not log header values, tokens, or request content.
        pass

    def send(self, status, body, content_type, *, dashboard=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
                         "form-action 'none'; connect-src 'self'; img-src 'self' data:; "
                         + ("style-src 'unsafe-inline'; script-src 'unsafe-inline'" if dashboard
                            else "style-src 'self'; script-src 'self'"))
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, status, value):
        self.send(status, json.dumps(value, allow_nan=False).encode(), "application/json; charset=utf-8")

    def trusted_host(self):
        # Restrict Host to the exact numeric loopback listener; protects against DNS rebinding.
        return self.headers.get_all("Host") == [f"127.0.0.1:{self.server.server_port}"]

    def do_GET(self):
        if not self.trusted_host():
            return self.json_response(403, {"error": "Loopback Host required"})
        if self.path == "/":
            html = (ASSETS / "index.html").read_text(encoding="utf-8").replace("@@TOKEN@@", self.server.state.token)
            return self.send(200, html.encode(), "text/html; charset=utf-8")
        if self.path in ("/app.js", "/style.css"):
            filename = self.path[1:]
            return self.send(200, (ASSETS / filename).read_bytes(),
                             "text/javascript; charset=utf-8" if filename.endswith(".js") else "text/css; charset=utf-8")
        if self.path == "/api/status":
            return self.json_response(200, self.server.state.summary())
        if self.path == "/api/catalog":
            return self.json_response(200, {"components": builtin_registry().discover()})
        if self.path == "/api/mcp-config":
            return self.json_response(200, {"config": self.server.state.mcp_config()})
        if self.path.startswith("/dashboard/") and ID.fullmatch(self.path[11:]):
            with self.server.state.lock:
                job = self.server.state.jobs.get(self.path[11:])
                dashboard = job.dashboard if job else None
            if dashboard:
                return self.send(200, dashboard.encode(), "text/html; charset=utf-8", dashboard=True)
        return self.json_response(404, {"error": "Unknown route"})

    def do_POST(self):
        if not self.trusted_host() or self.headers.get_all("Origin") != [self.server.origin]:
            return self.json_response(403, {"error": "Same-origin loopback required"})
        tokens = self.headers.get_all("X-Demo-Token")
        if (not tokens or len(tokens) != 1
                or not hmac.compare_digest(tokens[0].encode("latin-1"), self.server.state.token.encode("ascii"))):
            return self.json_response(403, {"error": "Session token required"})
        if self.path != "/api/run":
            return self.json_response(404, {"error": "Unknown route"})
        try:
            lengths = self.headers.get_all("Content-Length")
            if (self.headers.get_all("Transfer-Encoding") or not lengths or len(lengths) != 1
                    or not re.fullmatch(r"[0-9]{1,3}", lengths[0])
                    or self.headers.get_all("Content-Type") != ["application/json"]):
                raise ValueError()
            length = int(lengths[0])
            if not 1 <= length <= 256 or self.headers.get_content_type() != "application/json":
                raise ValueError()
            def unique_object(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError("duplicate key")
                    result[key] = value
                return result
            body = json.loads(self.rfile.read(length), object_pairs_hook=unique_object)
            if not isinstance(body, dict) or set(body) != {"workflow"} or not isinstance(body["workflow"], str):
                raise ValueError()
        except (ValueError, OSError, TypeError, UnicodeError):
            return self.json_response(400, {"error": "Only an allowlisted synthetic workflow is accepted"})
        status, result = self.server.state.start(body["workflow"])
        return self.json_response(status, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--enable-mcp", action="store_true")
    args = parser.parse_args(argv)
    state = DemoState(args.root, enable_mcp=args.enable_mcp)
    try:
        with DemoServer(args.port, state) as server:
            print(f"Finthesis local demo: {server.origin}", flush=True)
            print("Synthetic-only; Ctrl+C to stop. No outside network or brokerage calls.", flush=True)
            if not args.no_browser:
                try:
                    webbrowser.open(server.origin)
                except OSError:
                    pass
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except OSError:
        print("Unable to bind the local demo port; retry with --port 0.", file=sys.stderr)
        return 1
    finally:
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
