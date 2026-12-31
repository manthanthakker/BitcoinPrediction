"""Metadata-only validation tests; custom components are deliberately unimportable."""

from dataclasses import replace
from datetime import datetime, timezone
import sys
import unittest
from unittest.mock import patch

from finthesis.core.catalog import builtin_registry
from finthesis.core.contracts import ComponentManifest
from finthesis.core.registry import Compatibility, ComponentDescriptor, Parameter, ResourceHints
from finthesis.core.research_spec import (
    BacktestPlan, BenchmarkPlan, Budget, ComponentRef, DataPlan, EvaluatePlan,
    HypothesisPlan, InferPlan, ResearchSpec, TaskPlan, TimeRange, TrainPlan,
)
from finthesis.core.validation import ValidationPolicy, validate

START = datetime(2024,1,2,tzinfo=timezone.utc)
END = datetime(2024,2,1,tzinfo=timezone.utc)
BUDGET = Budget(60,1,0,False)


def ref(kind, name, params=None, version="0.1.0"):
    return ComponentRef(kind,name,version,params or {})


def spec(plan, budget=BUDGET, **kwargs):
    return ResearchSpec(END, "UTC", "utc_daily", 42, budget, plan, **kwargs)


DATA = DataPlan(ref("dataset","finthesis/synthetic-bars"),TimeRange(START,END),
                ("BTC-USD",), (ref("feature","technical/sma"),))
TASK = TaskPlan(ref("task","finthesis/log-return"),1,"utc_day","close")
MODEL = ref("model","finthesis/persistence")
SMA = ref("strategy","reference/sma-long-cash",{"asset":"BTC-USD"})
PORTFOLIO = ref("evaluator","reference/portfolio-scores",{"period":"UTC day","currency":"USD"})
RETURNS = ref("evaluator","reference/return-errors")
DIRECTION = ref("evaluator","reference/direction-scores")
BACKTEST = BacktestPlan(DATA,SMA,(PORTFOLIO,),10000,"USD",5,1)


def codes(result):
    return {issue.code for issue in result.issues if issue.severity=="error"}


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.registry = builtin_registry()

    def test_dry_run_default_normalization_and_no_imports(self):
        before = set(sys.modules)
        with patch("builtins.__import__", side_effect=AssertionError("Unexpected import")), \
             patch("builtins.open", side_effect=AssertionError("Unexpected file access")):
            result = validate(spec(BACKTEST),self.registry)
        self.assertTrue(result.valid, result.issues)
        self.assertEqual(set(sys.modules),before)
        self.assertEqual(result.spec.plan.data.features[0].parameters["window"],20)
        self.assertEqual(result.spec.plan.strategy.parameters["window"],20)
        self.assertEqual(result.spec.plan.strategy.parameters["threshold"],0.0)
        self.assertNotEqual(spec(BACKTEST).fingerprint(),result.spec.fingerprint())
        self.assertEqual(len(result.requirements),4)
        self.assertTrue(any(i.code=="snapshot_unverified" for i in result.issues))
        self.assertEqual(result.requirements[0].data_license,"MIT")
        self.assertTrue(validate(result.spec,self.registry).valid)
        self.assertEqual(validate(result.spec,self.registry).spec.fingerprint(),result.spec.fingerprint())

    def test_invalid_component_versions_types_and_params(self):
        for f,code in (
            (ref("feature","unknown/feature"),"component_resolution"),
            (ref("feature","technical/sma",version="0.2.0"),"component_resolution"),
            (ref("feature","finthesis/persistence"),"component_resolution"),
            (ref("feature","technical/sma",{"window":True}),"invalid_parameter"),
            (ref("feature","technical/sma",{"window":0}),"invalid_parameter"),
            (ref("feature","technical/sma",{"window":1.0}),"invalid_parameter"),
            (ref("feature","technical/sma",{"extra":1}),"unknown_parameter"),
            (ref("feature","technical/macd",{"fast_window":30}),"parameter_relation"),
        ):
            result = validate(spec(InferPlan(replace(DATA,features=(f,)),TASK,MODEL,"offline")),self.registry)
            self.assertFalse(result.valid)
            self.assertIn(code,codes(result),result.issues)

    def test_sma_window_feature_and_asset_checks(self):
        for plan,code in (
            (replace(BACKTEST,strategy=ref("strategy","reference/sma-long-cash",{"asset":"BTC-USD","window":10})),
             "feature_parameter_mismatch"),
            (replace(BACKTEST,data=replace(DATA,features=())),"missing_fields"),
            (replace(BACKTEST,strategy=ref("strategy","reference/sma-long-cash",{"asset":"OTHER"})),
             "asset_mismatch"),
            (replace(BACKTEST,evaluators=(RETURNS,)),"evidence_mismatch"),
            (replace(BACKTEST,currency="EUR"),"currency_mismatch"),
            (replace(BACKTEST,data=replace(DATA,features=(ref("feature","technical/sma",{"window":10}),
                                                        ref("feature","technical/sma",{"window":20})))),
             "ambiguous_feature"),
        ):
            self.assertIn(code,codes(validate(spec(plan),self.registry)))

    def test_train_infer_evaluation_compatibility(self):
        mean = ref("model","finthesis/historical-mean")
        forest = ref("model","finthesis/random-forest",{"feature_fields":["sma","close"]})
        self.assertTrue(validate(spec(TrainPlan(DATA,TASK,forest)),self.registry).valid)
        self.assertIn("operation_mismatch",codes(validate(spec(TrainPlan(DATA,TASK,MODEL)),self.registry)))
        self.assertIn("checkpoint_required",codes(validate(spec(InferPlan(DATA,TASK,mean,"offline")),self.registry)))
        self.assertIn("checkpoint_unexpected",codes(validate(spec(InferPlan(DATA,TASK,MODEL,"offline","some-id")),self.registry)))
        self.assertTrue(validate(spec(InferPlan(DATA,TASK,mean,"offline","some-id")),self.registry).valid)
        missing = ref("model","finthesis/random-forest",{"feature_fields":["unknown"]})
        self.assertIn("missing_fields",codes(validate(spec(TrainPlan(DATA,TASK,missing)),self.registry)))
        for fields in ([], ["x","x"], [""]):
            bad = ref("model","finthesis/random-forest",{"feature_fields":fields})
            self.assertIn("invalid_feature_fields",codes(validate(spec(TrainPlan(DATA,TASK,bad)),self.registry)))
        forecast = EvaluatePlan((RETURNS,),"forecast","pred","labels",TASK)
        self.assertTrue(validate(spec(forecast),self.registry).valid)
        self.assertIn("output_mismatch",codes(validate(spec(replace(forecast,evaluators=(DIRECTION,))),self.registry)))
        self.assertIn("evidence_mismatch",codes(validate(spec(replace(forecast,evaluators=(PORTFOLIO,))),self.registry)))

    def test_resource_network_data_rights_and_no_file_access(self):
        file_data = replace(DATA,dataset=ref("dataset","finthesis/local-bars",{
            "path":"/unverified/data.csv","source_revision":"v1","license":"LicenseRef-User",
            "price_unit":"USD/BTC","volume_unit":"BTC",
        }))
        plan = replace(BACKTEST,data=file_data)
        with patch("builtins.open",side_effect=AssertionError("Unexpected file access")):
            result = validate(spec(plan),self.registry)
        self.assertTrue(result.valid,result.issues)
        self.assertTrue(result.requirements[0].resources.local_files_required)
        self.assertTrue(any(i.code=="data_rights_unverified" for i in result.issues))
        self.assertIn("local_file_policy",codes(validate(spec(plan),self.registry,
                            policy=ValidationPolicy(allow_local_files=False))))
        for placeholder in ("UNKNOWN", " UNKNOWN ", "NOASSERTION", "NONE", " MIT "):
            rights = replace(file_data.dataset,parameters={**file_data.dataset.parameters,"license":placeholder})
            self.assertIn("data_license_missing",codes(validate(spec(replace(plan,data=replace(file_data,dataset=rights))),self.registry)))
        missing = replace(file_data.dataset,parameters={"path":"/missing.csv"})
        self.assertIn("missing_parameter",codes(validate(spec(replace(plan,data=replace(file_data,dataset=missing))),self.registry)))

    def test_custom_plugins_composable_without_loading_code(self):
        descriptor = ComponentDescriptor(
            ComponentManifest("custom/momentum","feature","1.0.0","Test","MIT",
                              network_required=True),
            "not_a_real_module:Momentum",
            (Parameter("window","integer",default=3,minimum=1),),
            resources=ResourceHints(cpu_cores=2,gpus=1,memory_mb=128),
            compatibility=Compatibility(required_fields=("close",),provided_fields=("momentum",)))
        self.registry.register(descriptor)
        data = replace(DATA,features=(ref("feature","custom/momentum",version="1.0.0"),))
        model = ref("model","finthesis/random-forest",{"feature_fields":["momentum"]})
        plan = TrainPlan(data,TASK,model)
        self.assertIn("network_budget",codes(validate(spec(plan),self.registry)))
        online = replace(BUDGET,allow_network=True)
        with patch("builtins.__import__",side_effect=AssertionError("Plugin imported")):
            result = validate(spec(plan,online),self.registry)
        self.assertTrue(result.valid,result.issues)
        self.assertEqual(result.spec.plan.data.features[0].parameters["window"],3)
        self.assertNotIn("not_a_real_module",sys.modules)
        self.assertIn("resource_limit",codes(validate(spec(plan,online),self.registry,
                            policy=ValidationPolicy(max_gpus=0,max_cpu_cores=1,max_memory_mb=64))))

    def test_time_calendar_and_malformed_spec(self):
        payload = spec(BACKTEST).to_dict()
        payload["plan"]["data"]["interval"]["start"] = payload["plan"]["data"]["interval"]["end"]
        self.assertIn("invalid_spec",codes(validate(payload,self.registry)))
        bad_calendar = replace(spec(BACKTEST),calendar="custom_exchange")
        self.assertIn("calendar_mismatch",codes(validate(bad_calendar,self.registry)))

    def test_benchmark_defaults_canonical_numeric_and_hypothesis_remap(self):
        a = spec(BACKTEST)
        b = spec(replace(BACKTEST,strategy=ref("strategy","reference/sma-long-cash",
                         {"asset":"BTC-USD","threshold":1})))
        benchmark = BenchmarkPlan((a,b),a.fingerprint())
        hypothesis = HypothesisPlan("Test",benchmark,b.fingerprint(),"total_return","higher",.01)
        result = validate(spec(hypothesis,replace(BUDGET,max_seconds=120)),self.registry)
        self.assertTrue(result.valid,result.issues)
        arms = result.spec.plan.benchmark.experiments
        self.assertEqual(result.spec.plan.benchmark.baseline,arms[0].fingerprint())
        self.assertEqual(result.spec.plan.candidate,arms[1].fingerprint())
        b_float = spec(replace(b.plan,strategy=replace(b.plan.strategy,parameters={"asset":"BTC-USD","threshold":1.0})))
        self.assertEqual(validate(b,self.registry).spec.fingerprint(),validate(b_float,self.registry).spec.fingerprint())
        duplicate = spec(replace(BACKTEST,strategy=replace(SMA,parameters={"asset":"BTC-USD","window":20,"threshold":0.0})))
        bench = spec(BenchmarkPlan((a,duplicate),a.fingerprint()),replace(BUDGET,max_seconds=120))
        self.assertIn("normalization_conflict",codes(validate(bench,self.registry)))

    def test_explicit_calendar_schema_and_coverage(self):
        params = {
            "path":"/unverified/data.csv","source_revision":"r1","license":"MIT",
            "price_unit":"USD","volume_unit":"shares",
        }
        calendar = dict(id="exchange",start=START.isoformat(),end=END.isoformat(),
                        closes=["2024-01-03T21:00:00Z","2024-01-04T21:00:00Z"],
                        delivery_delay={"minutes":1})
        def with_calendar(value, calendar_id="exchange", **extra):
            data = replace(DATA, dataset=ref("dataset","finthesis/local-bars",
                                          {**params,"calendar":value,**extra}))
            return replace(spec(replace(BACKTEST,data=data)),calendar=calendar_id)
        self.assertTrue(validate(with_calendar(calendar),self.registry).valid)
        for value in (
            {"id":"exchange"},
            {**calendar,"start":"2024-01-02"},
            {**calendar,"end":"2024-01-05T00:00:00Z"},
            {**calendar,"closes":list(reversed(calendar["closes"]))},
            {**calendar,"closes":[calendar["closes"][0]]*2},
            {**calendar,"closes":["2023-01-02T21:00:00Z"]},
            {**calendar,"delivery_delay":{"minutes":-1}},
            {**calendar,"delivery_delay":{"bogus":1}},
        ):
            self.assertIn("invalid_calendar",codes(validate(with_calendar(value),self.registry)))
        self.assertIn("invalid_calendar",codes(validate(with_calendar(
            {**calendar,"id":"utc_daily"},"utc_daily"),self.registry)))
        self.assertIn("invalid_calendar",codes(validate(with_calendar(calendar,delivery_delay={"minutes":1}),self.registry)))

    def test_hypothesis_rejects_static_cohort_mismatch_benchmark_warns(self):
        a = spec(InferPlan(DATA,TASK,MODEL,"offline"))
        b = spec(InferPlan(DATA,replace(TASK,horizon=2),MODEL,"offline"))
        benchmark = BenchmarkPlan((a,b),a.fingerprint())
        budget = replace(BUDGET,max_seconds=120)
        result = validate(spec(benchmark,budget),self.registry)
        self.assertTrue(result.valid,result.issues)
        self.assertTrue(any(issue.code=="cohort_mismatch" and issue.severity=="warning"
                            for issue in result.issues))
        hypothesis = HypothesisPlan("Test",benchmark,b.fingerprint(),"mae","lower",.01)
        self.assertIn("cohort_mismatch",codes(validate(spec(hypothesis,budget),self.registry)))

    def test_task_parameter_cohort_uses_normalized_configuration(self):
        task_desc = ComponentDescriptor(
            ComponentManifest("custom/target", "task", "1.0.0", "Target", "MIT",
                              capabilities=("point", "utc_day")),
            "not_real:Target",
            (Parameter("threshold", "number", default=0.0),),
            compatibility=Compatibility(task_outputs=("point",), horizon_units=("utc_day",)),
        )
        model_desc = ComponentDescriptor(
            ComponentManifest("custom/model", "model", "1.0.0", "Model", "MIT",
                              capabilities=("point", "inference-only")),
            "not_real:Model",
            compatibility=Compatibility(task_outputs=("point",), checkpoint="forbidden"),
        )
        self.registry.register(task_desc)
        self.registry.register(model_desc)
        model = ref("model","custom/model",version="1.0.0")
        a_task = replace(TASK,component=ref("task","custom/target",version="1.0.0"))
        b_task = replace(a_task,component=replace(a_task.component,parameters={"threshold":0.5}))
        a = spec(InferPlan(DATA,a_task,model,"offline"))
        b = spec(InferPlan(DATA,b_task,model,"offline"))
        budget = replace(BUDGET,max_seconds=120)
        benchmark = BenchmarkPlan((a,b),a.fingerprint())
        self.assertTrue(any(issue.code=="cohort_mismatch" for issue in
                            validate(spec(benchmark,budget),self.registry).issues))
        hypothesis = HypothesisPlan("Test",benchmark,b.fingerprint(),"mae","lower",.01)
        self.assertIn("cohort_mismatch",codes(validate(spec(hypothesis,budget),self.registry)))
        # Explicit default versus implicit default means the same task. A
        # different seed makes the arm distinct without changing the cohort.
        same = replace(a,seed=43,plan=replace(a.plan,task=replace(a_task,
                    component=replace(a_task.component,parameters={"threshold":0}))))
        pair = BenchmarkPlan((a,same),a.fingerprint())
        result = validate(spec(pair,budget),self.registry)
        self.assertTrue(result.valid,result.issues)
        self.assertFalse(any(issue.code=="cohort_mismatch" for issue in result.issues))

    def test_descriptor_metadata_invalid_refs(self):
        entry = self.registry.lookup("technical/sma")
        with self.assertRaises(ValueError):
            replace(entry,compatibility=Compatibility(fields_parameter="unknown"))
        with self.assertRaises(ValueError):
            Compatibility(task_outputs=("unknown",))


if __name__ == "__main__":
    unittest.main()
