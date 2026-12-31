"""Scoped service contract and optional actual official SDK stdio subprocess."""
import asyncio
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SRC=Path(__file__).resolve().parents[1]/"src"
sys.path.insert(0,str(SRC))
from finthesis.experiences.mcp.__main__ import synthetic_demo,code_identity
from finthesis.experiences.mcp.service import ResearchTools
from finthesis.sdk import ResearchClient


class MCPToolTests(unittest.TestCase):
    def test_scoped_facade_sdk_parity_denials_and_idempotency(self):
        with TemporaryDirectory() as folder:
            c=ResearchClient.local(folder,code_sha256="a"*64)
            approved=synthetic_demo(c)
            plan_id=approved.plan.fingerprint()
            disabled=ResearchTools(c,(approved,))
            self.assertFalse(disabled.invoke("submit",plan_id=plan_id)["ok"])
            tools=ResearchTools(c,(approved,),allow_submit=True)
            catalog=tools.invoke("catalog",limit=1)
            self.assertTrue(catalog["ok"])
            self.assertEqual(catalog["value"]["next_offset"],1)
            self.assertEqual(tools.invoke("describe",component_id="finthesis/persistence")["value"],
                             c.describe("finthesis/persistence"))
            self.assertTrue(tools.invoke("validate",spec=approved.plan.spec.to_dict())["value"]["valid"])
            schema=tools.invoke("schema")["value"]["json_schema"]
            self.assertEqual(len(schema["oneOf"]),6)
            unknown=tools.invoke("submit",plan_id="f"*64)
            self.assertFalse(unknown["ok"])
            self.assertFalse(tools.invoke("status",run_id="../secret")["ok"])
            self.assertFalse(tools.invoke("submit",plan_id=plan_id,path="/etc/passwd")["ok"])
            self.assertFalse(tools.invoke("shell",command="whoami")["ok"])
            # A malicious proposal can be rejected without opening a file or
            # automatically registering any path/provider/credential.
            proposal=approved.plan.spec.to_dict()
            proposal["plan"]["data"]["dataset"]["parameters"]["api_key"]="do-not-echo"
            with patch("builtins.open",side_effect=AssertionError("validation file access")):
                rejection=tools.invoke("validate",spec=proposal)
            self.assertFalse(rejection["ok"])
            self.assertNotIn("do-not-echo",str(rejection))
            self.assertFalse(tools.invoke("catalog",limit=1000)["ok"])
            result=tools.invoke("submit",plan_id=plan_id)
            self.assertTrue(result["ok"],result)
            run=result["value"]["run_id"]
            self.assertEqual(result["value"]["status"],"succeeded")
            self.assertTrue(tools.invoke("submit",plan_id=plan_id)["value"]["reused"])
            self.assertFalse(tools.invoke("cancel",run_id=run)["ok"])
            direct=c.submit(approved.plan,approved.bindings)
            self.assertEqual(direct.record.run_id,run)
            outputs=tools.invoke("artifacts",run_id=run)["value"]["items"]
            artifact,=outputs
            self.assertEqual(artifact["artifact"]["kind"],"predictions")
            prediction=tools.invoke("get_artifact",run_id=run,artifact_digest=artifact["artifact"]["digest"])
            expected=next(row.artifact for row in direct.manifest.outputs if row.artifact.kind=="predictions")
            self.assertEqual(prediction["value"]["artifact"]["digest"],expected.digest)
            self.assertEqual(prediction["value"]["payload"]["records"]["total"],2)
            self.assertFalse(tools.invoke("get_artifact",run_id=run,
                             artifact_digest=approved.bindings["dataset:root.bind-data"].digest)["ok"])

    def test_compare_saved_metrics_and_explicit_chart_scope(self):
        from datetime import datetime,timedelta,timezone
        from finthesis.engine.artifacts.records import TaskIdentity,PredictionEvidence,PredictionRecord,LabelEvidence,LabelRecord
        from finthesis.sdk import ResearchSpec,Budget,TaskPlan,ComponentRef,EvaluatePlan,EvaluationPolicy
        from finthesis.experiences.mcp.service import ApprovedPlan
        origin=datetime(2024,1,2,tzinfo=timezone.utc)
        end=origin+timedelta(days=1)
        cutoff=end+timedelta(days=1)
        task=TaskPlan(ComponentRef("task","finthesis/log-return","0.1.0"),1,"utc_day","close")
        identity=TaskIdentity(task.component.id,task.component.version,1,"utc_day","utc_daily","point","close")
        with TemporaryDirectory() as folder:
            c=ResearchClient.local(folder,code_sha256="b"*64,evaluation_policy=EvaluationPolicy(cutoff))
            label=c.put_artifact("settled_labels",LabelEvidence(identity,cutoff,(LabelRecord("A",origin,end,end,.1),)))
            evaluator=ComponentRef("evaluator","reference/return-errors","0.1.0")
            approved=[]
            for name,value in (("base",0.),("candidate",.08)):
                pred=c.put_artifact("predictions",PredictionEvidence(identity,"custom/"+name,"1.0.0",
                                        (PredictionRecord("A",origin,end,value=value),)))
                spec=ResearchSpec(cutoff,"UTC","utc_daily",42,Budget(60,1,0,False),
                                  EvaluatePlan((evaluator,),"forecast",pred.digest,label.digest,task))
                plan=c.plan(spec)
                approved.append(ApprovedPlan(name,plan,{f"external:predictions:{pred.digest}":pred,
                                           f"external:settled_labels:{label.digest}":label}))
            svc=ResearchTools(c,approved,allow_submit=True)
            runs=[svc.submit(item.plan.fingerprint())["run_id"] for item in approved]
            left,right={"run_id":runs[0]},[{"run_id":runs[1]}]
            comparison=svc.invoke("compare",baseline=left,candidates=right)
            self.assertTrue(comparison["ok"],comparison)
            self.assertIsNone(comparison["value"]["cohort"]["items"][0]["actual"])
            self.assertFalse(svc.invoke("report",baseline=left,candidates=right)["ok"])
            self.assertFalse(svc.invoke("compare",baseline={"run_id":"f"*64},candidates=right)["ok"])
            chart=ResearchTools(c,[ApprovedPlan(item.label,item.plan,item.bindings,
                                  frozenset({"metrics","predictions","settled_labels"})) for item in approved])
            self.assertAlmostEqual(chart.compare(left,right)["cohort"]["items"][0]["actual"],.1)
            self.assertIn("<svg",chart.report(left,right)["svg"])

    @unittest.skipUnless(find_spec("mcp"),"Optional official MCP SDK not installed")
    def test_actual_stdio_initialize_tools_and_run(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        from importlib.metadata import version
        self.assertEqual(version("mcp"),"1.30.0")
        async def run(root):
            params=StdioServerParameters(command=sys.executable,args=["-m","finthesis.experiences.mcp",
                "--root",str(root),"--synthetic-demo","--enable-submit"],
                env={**os.environ,"PYTHONPATH":os.pathsep.join(str(Path(x or ".").resolve()) for x in sys.path)})
            async with stdio_client(params) as (reader,writer):
                async with ClientSession(reader,writer) as session:
                    await session.initialize()
                    catalog=await session.list_tools()
                    self.assertIn("submit",{tool.name for tool in catalog.tools})
                    schema=await session.call_tool("schema",arguments={})
                    import jsonschema
                    self.assertFalse(schema.isError)
                    spec_schema=schema.structuredContent["value"]["json_schema"]
                    jsonschema.Draft202012Validator.check_schema(spec_schema)
                    self.assertNotIn("shell",{tool.name for tool in catalog.tools})
                    approved=await session.call_tool("approved_plans",arguments={})
                    self.assertFalse(approved.isError)
                    item,=approved.structuredContent["value"]["items"]
                    jsonschema.validate(item["spec"],spec_schema)
                    bad=await session.call_tool("submit",arguments={"plan_id":"f"*64})
                    self.assertTrue(bad.isError)
                    result=await session.call_tool("submit",arguments={"plan_id":item["plan_id"]})
                    self.assertFalse(result.isError,result)
                    self.assertEqual(result.structuredContent["value"]["status"],"succeeded")
                    outputs=await session.call_tool("artifacts",arguments={"run_id":item["run_id"]})
                    artifact,=outputs.structuredContent["value"]["items"]
                    return item,artifact["artifact"]["digest"]
        with TemporaryDirectory() as folder:
            item,digest=asyncio.run(asyncio.wait_for(run(Path(folder)/"mcp"),timeout=30))
            c=ResearchClient.local(Path(folder)/"sdk",code_sha256=code_identity())
            demo=synthetic_demo(c)
            result=c.submit(demo.plan,demo.bindings)
            self.assertEqual(result.record.run_id,item["run_id"])
            direct=next(row.artifact for row in result.manifest.outputs if row.artifact.kind=="predictions")
            self.assertEqual(digest,direct.digest)
            # Actual CLI on independent workspace, same demo specification,
            # actual implementation SHA and frozen input artifact identities.
            import subprocess,json
            workspace=Path(folder)/"cli"
            command=[sys.executable,"-m","finthesis.experiences.cli","--workspace",str(workspace)]
            cfg=subprocess.check_output(command+["prepare-demo"],cwd=SRC.parent,
                 env={**os.environ,"PYTHONPATH":str(SRC)},text=True,timeout=30)
            config_path=Path(folder)/"cli-demo.json"
            config_path.write_text(cfg)
            run=json.loads(subprocess.check_output(command+["run",str(config_path)],cwd=SRC.parent,
                 env={**os.environ,"PYTHONPATH":str(SRC)},text=True,timeout=30))
            self.assertEqual(run["record"]["run_id"],item["run_id"])
            self.assertEqual(next(row["artifact"]["digest"] for row in run["manifest"]["outputs"]
                                  if row["artifact"]["kind"]=="predictions"),digest)
