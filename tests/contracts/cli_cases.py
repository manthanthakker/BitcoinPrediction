"""Real local CLI and same-SDK artifact/metric parity."""
from dataclasses import replace
from datetime import datetime,timedelta,timezone
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from finthesis.experiences.cli.config import RunConfig,read_document
from finthesis.experiences.cli.main import main,implementation_sha256
from finthesis.sdk import (
    Budget,ComponentRef,EvaluationPolicy,EvaluatePlan,ResearchClient,ResearchSpec,
    TaskPlan,to_jsonable,
)
from finthesis.engine.artifacts.records import (
    LabelEvidence,LabelRecord,PredictionEvidence,PredictionRecord,TaskIdentity,
)

D=datetime(2025,1,1,tzinfo=timezone.utc)
DAY=timedelta(days=1)
TASK=TaskPlan(ComponentRef("task","finthesis/log-return","0.1.0"),1,"utc_day","close")
IDENTITY=TaskIdentity(TASK.component.id,TASK.component.version,1,"utc_day","utc_daily","point","close")


class CLITests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.workspace=self.root/"workspace"

    def write(self,name,value):
        path=self.root/name
        path.write_text(json.dumps(to_jsonable(value)))
        return str(path)

    def invoke(self,*args,code=0):
        out,err=StringIO(),StringIO()
        status=main(["--workspace",str(self.workspace),*args],stdout=out,stderr=err)
        self.assertEqual(status,code,err.getvalue()+out.getvalue())
        if err.getvalue():
            self.assertEqual(out.getvalue(),"")
            return json.loads(err.getvalue())
        return json.loads(out.getvalue())

    def test_catalog_help_prepare_demo_run_status_and_inspect(self):
        catalog=self.invoke("catalog","--family","model")
        self.assertTrue(any(item["id"]=="finthesis/persistence" for item in catalog))
        self.assertEqual(self.invoke("describe","finthesis/persistence")["id"],"finthesis/persistence")
        config=self.write("demo.json",self.invoke("prepare-demo"))
        self.assertTrue(self.invoke("validate",config)["valid"])
        planned=self.invoke("plan",config)
        first=self.invoke("run",config)
        self.assertFalse(first["reused"])
        run_id=first["record"]["run_id"]
        self.assertEqual(first["record"]["plan_sha256"],planned["plan_sha256"])
        self.assertEqual(self.invoke("status",run_id),first["record"])
        second=self.invoke("run",config)
        self.assertTrue(second["reused"])
        self.assertEqual(second["record"],first["record"])
        manifest=self.invoke("list",run_id)
        ref=next(row["artifact"] for row in manifest["outputs"] if row["artifact"]["kind"]=="predictions")
        evidence=self.invoke("inspect",self.write("ref.json",ref))
        self.assertEqual(len(evidence["records"]),2)
        self.assertTrue(all(row["value"]==0 for row in evidence["records"]))
        self.assertEqual(self.invoke("cancel",run_id)["run_id"],run_id)

    def test_metric_artifact_fingerprint_parity_and_saved_compare_report(self):
        cutoff=D+6*DAY
        policy=EvaluationPolicy(cutoff,bootstrap_resamples=20,minimum_origins=2)
        sdk=ResearchClient.local(self.workspace,code_sha256=implementation_sha256(),evaluation_policy=policy)
        labels=sdk.put_artifact("settled_labels",LabelEvidence(IDENTITY,cutoff,tuple(
            LabelRecord("BTC-USD",D+i*DAY,D+(i+1)*DAY,D+(i+1)*DAY,.125) for i in range(3))))
        run_ids=[]
        for index,value in enumerate((.25,.1875)):
            pred=sdk.put_artifact("predictions",PredictionEvidence(IDENTITY,"custom/model","1.0.0",tuple(
                PredictionRecord("BTC-USD",D+i*DAY,D+(i+1)*DAY,value=value) for i in range(3))))
            spec=ResearchSpec(cutoff,"UTC","utc_daily",42,Budget(60,1,0,False),
                EvaluatePlan((ComponentRef("evaluator","reference/return-errors","0.1.0"),),
                             "forecast",pred.digest,labels.digest,TASK))
            bindings={f"external:predictions:{pred.digest}":pred,f"external:settled_labels:{labels.digest}":labels}
            config=self.write(f"eval{index}.json",{"schema_version":1,"spec":spec.to_dict(),"bindings":bindings,
                                                   "evaluation_policy":policy})
            # Independent artifacts/runtime directory avoids merely reusing the
            # SDK record, while the identical source refs preserve identity.
            expected=sdk.submit(sdk.plan(spec),bindings)
            other=self.root/f"other{index}"
            other_sdk=ResearchClient.local(other,code_sha256=implementation_sha256(),evaluation_policy=policy)
            for ref in (pred,labels):
                self.assertEqual(other_sdk.put_artifact(ref.kind,sdk.get_artifact(ref)),ref)
            out,err=StringIO(),StringIO()
            self.assertEqual(main(["--workspace",str(other),"run",config],stdout=out,stderr=err),0,err.getvalue())
            actual=json.loads(out.getvalue())
            self.assertFalse(actual["reused"])
            self.assertEqual(actual["record"]["run_id"],expected.record.run_id)
            ref=next(row["artifact"] for row in actual["manifest"]["outputs"] if row["artifact"]["kind"]=="metrics")
            expected_ref=next(row.artifact for row in expected.manifest.outputs if row.artifact.kind=="metrics")
            self.assertEqual(ref,to_jsonable(expected_ref))
            run_ids.append(expected.record.run_id)
        selection=self.write("selection.json",{"baseline":{"run_id":run_ids[0]},
                                                "candidates":[{"run_id":run_ids[1]}]})
        report=self.invoke("compare",selection)
        self.assertAlmostEqual(next(row["improvement"] for row in report["deltas"] if row["metric"]=="mae"),.0625)
        self.assertIn("<svg",self.invoke("report",selection)["svg"])

    def test_malformed_input_no_runtime_access_and_stable_exit_codes(self):
        path=self.root/"broken.json"
        for raw in ('{"schema_version":1,"schema_version":2}', '{"x":NaN}', '{"x":1e999}', '{"x":[]}'):
            path.write_text(raw)
            with patch("finthesis.experiences.cli.main.ResearchClient.local",side_effect=AssertionError("no runtime")):
                self.assertEqual(self.invoke("run",str(path),code=2)["error"]["code"],"invalid_config")
        self.assertEqual(self.invoke("status","f"*64,code=4)["error"]["code"],"unknown_run")
        self.assertEqual(self.invoke("describe","unknown",code=4)["error"]["code"],"unknown_component")
        cfg=self.invoke("prepare-demo")
        cfg["spec"]["budget"]["allow_network"]=True
        self.assertEqual(self.invoke("run",self.write("network.json",cfg),code=2)["error"]["code"],"invalid_config")
        cfg["spec"]["budget"]["allow_network"]=False
        cfg["bindings"]={}
        self.assertEqual(self.invoke("run",self.write("missing.json",cfg),code=5)["error"]["code"],"execution_rejected")

    def test_backtest_policy_canonical_config_roundtrip(self):
        from examples.qqq_sma.run import generate_fixture,make_policy
        from finthesis.sdk import BacktestPolicy
        from finthesis.experiences.cli.config import backtest_policy
        source=make_policy(generate_fixture())
        policy=BacktestPolicy(source.replay,source.accounting,source.annualization,"a"*64,"b"*64)
        recovered=backtest_policy(to_jsonable(policy))
        self.assertEqual(recovered,policy)
        self.assertEqual(recovered.fingerprint(),policy.fingerprint())
        broken=to_jsonable(policy)
        broken["replay"]["sessions"][0]["open_at"]="2025-01-01"
        with self.assertRaisesRegex(ValueError,"timezone"):
            backtest_policy(broken)

    def test_unexpected_runtime_error_does_not_expose_detail(self):
        out,err=StringIO(),StringIO()
        def fail(*args,**kwargs):
            raise RuntimeError("secret path or credential")
        status=main(["--workspace",str(self.workspace),"catalog"],stdout=out,stderr=err,client_factory=fail)
        self.assertEqual(status,6)
        self.assertEqual(json.loads(err.getvalue())["error"]["code"],"runtime_error")
        self.assertNotIn("credential",err.getvalue())

    def test_optional_yaml_strictness(self):
        import importlib.util
        if importlib.util.find_spec("yaml") is None:
            self.skipTest("Optional PyYAML absent")
        path=self.root/"config.yaml"
        cfg=self.invoke("prepare-demo")
        import yaml
        path.write_text(yaml.safe_dump(cfg))
        self.assertEqual(RunConfig.read(path).spec,ResearchSpec.from_dict(cfg["spec"]))
        for text in ("a: 1\na: 2", "a: &x 1\nb: *x", "a: .nan", "a: !!python/object:os.system {}"):
            path.write_text(text)
            with self.assertRaises(ValueError):read_document(path)


if __name__=="__main__":
    unittest.main()
