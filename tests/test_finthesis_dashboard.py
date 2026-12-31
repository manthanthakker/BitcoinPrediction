"""Read-only dashboard integration over actual synthetic saved artifacts."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from finthesis.quickstart import run_backtest,run_forecast
from finthesis.experiences.dashboard import DashboardReader,render_html
from finthesis.engine.artifacts.store import ArtifactError
from finthesis.engine.runtime.executor import ExecutionError
from finthesis.engine.evaluation.hypothesis import persist_hypothesis_result
from finthesis.engine.artifacts.records import plain
from tests.contracts import hypothesis_cases


def inventory(path):
    return {str(file.relative_to(path)):(file.stat().st_mtime_ns,sha256(file.read_bytes()).hexdigest())
            for file in path.rglob("*") if file.is_file()}


class DashboardTests(unittest.TestCase):
    def test_backtest_diagnostics_read_only_catalog_trace_and_html(self):
        with TemporaryDirectory() as folder:
            workspace=Path(folder)/"backtest"
            result=run_backtest(workspace)
            run_id=result["run_id"]
            trace=Path(folder)/"trace.json"
            trace.write_text(json.dumps({"schema_version":1,"user_question":"credential-DO-NOT-RENDER",
              "entries":[{"sequence":1,"tool":"tools/list","ok":True,"request_sha256":"c"*64,"result_sha256":"d"*64},
                         {"sequence":2,"tool":"submit","ok":True,"request_sha256":"a"*64,
                          "result_sha256":"b"*64,"run_id":run_id,"status":"succeeded",
                          "arguments":{"api_key":"credential-DO-NOT-RENDER"},"artifact_ids":[result["metrics_ref"]["digest"]]}]}))
            checks=Path(folder)/"checks.json"
            checks.write_text(json.dumps([{"id":"finthesis/persistence","version":"0.1.0","status":"passed",
                                          "evidence":"credential-DO-NOT-RENDER"}]))
            before=inventory(workspace)
            with patch.object(Path,"mkdir",side_effect=AssertionError("dashboard must not create directories")), \
                 patch("socket.socket.connect",side_effect=AssertionError("dashboard never needs network")):
                reader=DashboardReader(workspace,catalog_checks=checks,trace_path=trace)
                safe=reader.snapshot(run_id=run_id)
                shown=reader.snapshot(run_id=run_id,include_rows=True)
            self.assertEqual(before,inventory(workspace))
            self.assertTrue(shown["read_only"])
            self.assertEqual(shown["selected_run_id"],run_id)
            self.assertEqual(shown["runs"][0]["status"],"succeeded")
            self.assertEqual(shown["catalog_status_counts"]["passed"],1)
            self.assertIn("untested",shown["catalog_status_counts"])
            summary=shown["selected"]["metrics"][0]
            values={m["name"]:m["value"] for m in summary["values"]}
            self.assertEqual(values,result["metrics"])
            self.assertNotIn("points",safe["selected"]["series"][0])
            self.assertEqual(len(shown["selected"]["series"][0]["points"]),8)
            self.assertEqual(len(shown["interfaces"]["trace"]["entries"]),2)
            self.assertNotIn("credential-DO-NOT-RENDER",json.dumps(shown))
            html=render_html(shown)
            self.assertIn("Net equity",html)
            self.assertIn("Exposure and drawdown",html)
            self.assertIn("Per-period simulated costs",html)
            self.assertIn("Content-Security-Policy",html)
            self.assertNotIn("credential-DO-NOT-RENDER",html)
            with self.assertRaises(ArtifactError):reader.artifacts.put("comparison",{})
            with self.assertRaises(ExecutionError):reader.runtime.request_cancel(run_id,1)
            self.assertEqual(before,inventory(workspace))

    def test_forecast_matched_labels_missing_and_corrupted_runtime(self):
        with TemporaryDirectory() as folder:
            workspace=Path(folder)/"forecast"
            result=run_forecast(workspace)
            reader=DashboardReader(workspace)
            scored=reader.snapshot(run_id=result["evaluation_run_id"],include_rows=True)
            series=scored["selected"]["series"][0]
            self.assertTrue(series["has_matched_labels"])
            self.assertEqual(len(series["points"]),3)
            self.assertTrue(all(row["actual"] is not None for row in series["points"]))
            self.assertIn("predicted vs settled actual",render_html(scored))
            inference=reader.snapshot(run_id=result["inference_run_id"],include_rows=True)
            self.assertFalse(inference["selected"]["series"][0]["has_matched_labels"])
            self.assertTrue(all(row["actual"] is None for row in inference["selected"]["series"][0]["points"]))
            unknown=reader.snapshot(run_id="d"*64)
            self.assertEqual(unknown["selected"]["status"],"no_verified_terminal_evidence")
            damaged=workspace/"runtime"/("e"*64)
            damaged.mkdir()
            (damaged/"run.json").write_text('{"private":"SECRET"}')
            broken=reader.snapshot(run_id="e"*64)
            self.assertTrue(any(r["status"]=="invalid_runtime_record" for r in broken["runs"]))
            self.assertNotIn("SECRET",json.dumps(broken))

    def test_running_job_is_incomplete_and_never_restarted(self):
        from threading import Event, Thread
        from finthesis.sdk import ResearchClient,ArtifactRef
        from finthesis.experiences.common import offline_demo_config
        from finthesis.engine.runtime.executor import LocalExecutor
        from finthesis.core.research_spec import ResearchSpec
        with TemporaryDirectory() as folder:
            client=ResearchClient.local(folder,code_sha256="c"*64)
            config=offline_demo_config(client)
            plan=client.plan(ResearchSpec.from_dict(config["spec"]))
            resolved={key:client.artifacts.artifact_value(ArtifactRef(**value)) for key,value in config["bindings"].items()}
            entered,released=Event(),Event()
            handlers=dict(client.executor.handlers)
            original=handlers["bind-data"]
            def block(stage,inputs,context):
                entered.set()
                if not released.wait(10):raise RuntimeError("fixture timeout")
                return original(stage,inputs,context)
            handlers["bind-data"]=block
            executor=LocalExecutor(client.executor.store,client.registry,handlers,code_sha256="c"*64)
            outcomes=[]
            worker=Thread(target=lambda:outcomes.append(executor.submit(plan,resolved)))
            worker.start()
            try:
                self.assertTrue(entered.wait(5))
                run_id=plan.idempotency_key({k:v.digest for k,v in resolved.items()},code_sha256="c"*64)
                reader=DashboardReader(folder)
                view=reader.snapshot(run_id=run_id)
                self.assertEqual(view["runs"][0]["status"],"running")
                self.assertEqual(view["runs"][0]["evidence_status"],"incomplete_running")
                self.assertEqual(view["selected"]["status"],"no_verified_terminal_evidence")
            finally:
                released.set()
                worker.join(15)
            self.assertFalse(worker.is_alive())
            self.assertEqual(outcomes[0].record.status,"succeeded")
            client.artifacts.publish_run(plan,outcomes[0].record)
            self.assertEqual(reader.snapshot(run_id=run_id)["runs"][0]["evidence_status"],"verified_terminal")

    def test_verified_comparison_and_hypothesis_result_in_read_only_mode(self):
        helper=hypothesis_cases.HypothesisTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        # Adapt fixture's existing runtime directory naming; no copying data.
        workspace=helper.store.root.parent
        helper.lifecycle.root.rename(workspace/"runtime")
        helper.lifecycle.root=workspace/"runtime"
        prepared=helper.prepare()
        protocol=helper.freeze(prepared)
        links=helper.execute(prepared)
        result=persist_hypothesis_result(helper.store,protocol,links)
        from finthesis.engine.evaluation.hypothesis import read_hypothesis_result
        decision=read_hypothesis_result(helper.store,result)
        baseline,candidate=decision.arms[:2]
        selection=workspace/"comparison.json"
        selection.write_text(json.dumps({"baseline":{"run_id":baseline.run_id,"attempt":baseline.attempt,"scope":baseline.scope},
                                         "candidates":[{"run_id":candidate.run_id,"attempt":candidate.attempt,"scope":candidate.scope}]}))
        reader=DashboardReader(workspace)
        before=inventory(workspace)
        with patch.object(Path,"mkdir",side_effect=AssertionError("read-only hypothesis verification must not mkdir")):
            view=reader.snapshot(run_id=candidate.run_id,include_rows=True,hypothesis_digest=result.digest,comparison_path=selection)
        self.assertEqual(before,inventory(workspace))
        self.assertEqual(view["selected"]["hypothesis"]["outcome"],decision.outcome)
        self.assertEqual(view["selected"]["comparison"]["status"],"verified_saved_comparison")
        self.assertIn("svg",view["selected"]["comparison"])
        self.assertIn("data:image/svg+xml;base64,",render_html(view))
