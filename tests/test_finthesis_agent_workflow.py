"""BYO agent instructions, approval boundary and opt-in real MCP QQQ trace."""
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from finthesis.experiences.agent_examples.qqq import ASSUMPTIONS,AGENT_INSTRUCTIONS
from examples.agent_workflow.run import run,server_environment


class BYOAgentWorkflowTests(unittest.TestCase):
    def test_clarification_gate_and_provider_neutral_instructions(self):
        self.assertEqual(ASSUMPTIONS["fee_bps"],10)
        self.assertEqual(ASSUMPTIONS["slippage_bps"],5)
        self.assertIn("not real historical QQQ",ASSUMPTIONS["data"])
        self.assertIn("get the user's acceptance",AGENT_INSTRUCTIONS)
        self.assertIn("validate(plan_id=...)",AGENT_INSTRUCTIONS)
        with TemporaryDirectory() as folder:
            output=Path(folder)/"not-created"
            with self.assertRaisesRegex(ValueError,"accept-synthetic"):
                run(output,accepted_synthetic=False)
            self.assertFalse(output.exists())

    @unittest.skipUnless(find_spec("mcp"),"Optional MCP SDK not installed")
    def test_agent_keys_are_not_forwarded_to_local_server(self):
        from unittest.mock import patch
        with patch.dict(os.environ,{"OPENAI_API_KEY":"mock-user-secret","APCA_API_SECRET_KEY":"mock-market-key"}):
            environment=server_environment()
        self.assertEqual(set(environment),{"PYTHONPATH"})
        self.assertNotIn("mock-user-secret",str(environment))
        self.assertNotIn("mock-market-key",str(environment))

    @unittest.skipUnless(find_spec("mcp") and os.environ.get("FINTHESIS_RUN_MCP_QQQ")=="1",
                         "Opt-in real local MCP three-arm QQQ fixture trace")
    def test_actual_mcp_trace_and_reference_metrics(self):
        with TemporaryDirectory() as folder:
            trace=run(folder,accepted_synthetic=True)
            final=trace["final"]
            self.assertEqual(final["status"],"succeeded")
            self.assertEqual(final["cohort_count"],16)
            self.assertEqual(len(final["metrics_artifacts"]),3)
            self.assertEqual([row["sequence"] for row in trace["entries"]],
                             list(range(1,len(trace["entries"])+1)))
            self.assertTrue(all(row["ok"] for row in trace["entries"]))
            self.assertTrue(all(len(row["request_sha256"])==64 and len(row["result_sha256"])==64
                                for row in trace["entries"]))
            self.assertNotIn(folder,json.dumps(trace))
            metric={row["scope"]:row["metrics"] for row in final["metrics_artifacts"]}
            # Preserve the negative F03.4 reference outcome, rather than
            # misrepresenting the simulation as a winning strategy.
            self.assertAlmostEqual(metric["arm-000"]["total_return"],-.09288009)
            self.assertAlmostEqual(metric["arm-001"]["total_return"],.17846946)
            self.assertEqual(metric["arm-002"]["total_return"],0.0)
            image=Path(folder)/"trace/qqq_comparison.svg"
            self.assertEqual(hashlib.sha256(image.read_bytes()).hexdigest(),final["report_sha256"])
            self.assertEqual(trace,json.loads((Path(folder)/"trace/agent_trace.json").read_text()))

if __name__=="__main__":
    unittest.main()
