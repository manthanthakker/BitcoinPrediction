"""Saved-evidence reporting only: actual artifact store and immutable manifests."""

from dataclasses import replace
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from finthesis.core.catalog import builtin_registry
from finthesis.core.research_spec import (
    BacktestPlan,Budget,ComponentRef,DataPlan,EvaluatePlan,ResearchSpec,TaskPlan,TimeRange,
)
from finthesis.engine.artifacts.records import (
    CohortRecord,DatasetBindingEvidence,DatasetProvenance,EquityEvidence,EquityRecord,
    LabelEvidence,LabelRecord,MetricEvidence,MetricRecord,PredictionEvidence,PredictionRecord,TaskIdentity,canonical,
)
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.backtest.accounting import AccountingConfig
from finthesis.engine.backtest.metrics import Annualization
from finthesis.engine.backtest.replay import ReplayConfig,utc_daily_sessions
from finthesis.engine.evaluation.comparison import (
    ComparisonError,IncompatibleRuns,MissingEvidence,RunSelection,compare_runs,render_svg,
)
from finthesis.engine.runtime.executor import LocalExecutor,LocalRunStore
from finthesis.engine.runtime.planner import BacktestPolicy,compile_plan

D=datetime(2024,1,2,tzinfo=timezone.utc)
DAY=timedelta(days=1)
END=D+5*DAY
CODE="a"*64
ASSET="BTC-USD"
VERSION="0.1.0"
CALENDAR="utc_daily"
BUDGET=Budget(60,1,0,False)
TASK=TaskIdentity("finthesis/log-return",VERSION,1,"utc_day",CALENDAR,"point","close")
PLAN_TASK=TaskPlan(ComponentRef("task",TASK.id,VERSION),1,"utc_day","close")
ERRORS=ComponentRef("evaluator","reference/return-errors",VERSION)
PORTFOLIO=ComponentRef("evaluator","reference/portfolio-scores",VERSION,{"currency":"USD","period":"UTC day"})


def spec(plan, seed=42):
    return ResearchSpec(END,"UTC",CALENDAR,seed,BUDGET,plan)


def forecast_rows(failed=False):
    return (
        PredictionRecord(ASSET,D,D+DAY,"failed",reason="fit_failed") if failed
        else PredictionRecord(ASSET,D,D+DAY,"ok",value=.02),
        PredictionRecord(ASSET,D+DAY,D+2*DAY,"ok",value=.03),
        PredictionRecord(ASSET,D+2*DAY,D+3*DAY,"ok",value=.04),
    )


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store=ArtifactStore(Path(self.temp.name)/"artifacts")
        self.lifecycle=LocalRunStore(Path(self.temp.name)/"lifecycle")
        self.registry=builtin_registry()

    def forecast(self,*,failure=False,metric_value=.9,seed=42,task=TASK,
                 records=None,actual=.01,handler_fail=False,policy=None):
        records=forecast_rows(failure) if records is None else records
        pred=self.store.put("predictions",PredictionEvidence(task,"finthesis/persistence",VERSION,records))
        labels=self.store.put("settled_labels",LabelEvidence(task,END,(
            LabelRecord(ASSET,D,D+DAY,D+DAY,actual),
            LabelRecord(ASSET,D+DAY,D+2*DAY,D+2*DAY,.02),
        )))
        cohort=tuple(CohortRecord(r.asset,r.origin_at,r.target_end,
                     r.status if r.status!="ok" else "ok" if r.origin_at in (D,D+DAY) else "pending",
                     r.reason if r.status!="ok" else None if r.origin_at in (D,D+DAY) else "label pending")
                     for r in records)
        scores=tuple(row for row in cohort if row.status=="ok")
        metric=self.store.put("metrics",MetricEvidence("forecast",cohort,
            (MetricRecord("mae",metric_value,"log return","lower",len(scores),
                          evaluator_id=ERRORS.id,evaluator_version=VERSION),),
            (pred,labels),CALENDAR,task,policy_sha256=sha256(canonical(policy)).hexdigest() if policy else None,
            policy=policy))
        plan_task=TaskPlan(ComponentRef("task",task.id,task.version,task.parameters),
                           task.horizon,task.horizon_unit,task.price_field)
        plan=compile_plan(spec(EvaluatePlan((ERRORS,),"forecast","pred","labels",plan_task),seed),self.registry)
        def evaluate(stage,values,context):
            if handler_fail: raise RuntimeError("fixture failed")
            return {"result":self.store.artifact_value(metric)}
        executor=LocalExecutor(self.lifecycle,self.registry,{"evaluate":evaluate},code_sha256=CODE)
        result=executor.submit(plan,{"external:predictions:pred":self.store.artifact_value(pred),
                                     "external:settled_labels:labels":self.store.artifact_value(labels)})
        manifest=self.store.publish_run(plan,result.record)
        return RunSelection(manifest.run_id,label=f"run {seed}")

    def test_saved_values_not_recomputed_and_plot_gaps(self):
        baseline=self.forecast(metric_value=.9,seed=1)
        candidate=self.forecast(metric_value=.7,seed=2)
        # Saved values deliberately differ from what actual MAE computation
        # would return. Reader must not evaluate again.
        with patch("builtins.__import__",side_effect=AssertionError("Unexpected plugin import")):
            report=compare_runs(self.store,baseline,(candidate,))
        self.assertEqual(report.arms[0].metrics[0].value,.9)
        self.assertEqual(report.arms[1].metrics[0].value,.7)
        self.assertAlmostEqual(report.deltas[0].delta,-.2)
        self.assertAlmostEqual(report.deltas[0].improvement,.2)
        self.assertEqual(report.deltas[0].baseline_samples,2)
        self.assertIsNone(report.deltas[0].uncertainty)
        self.assertEqual(report.cohort[-1].cells[0].status,"pending")
        self.assertIsNone(report.cohort[-1].actual)
        self.assertEqual(report.plot_series[0].points[-1].value,None)
        svg=render_svg(report)
        self.assertEqual(ElementTree.fromstring(svg).tag,"{http://www.w3.org/2000/svg}svg")
        self.assertIn("Saved values only",svg)
        self.assertEqual(render_svg(report),svg)
        self.assertEqual(report.to_dict()["deltas"][0]["baseline_value"],.9)

    def test_frozen_policy_identity_gates_saved_delta(self):
        policy={"as_of":END,"threshold":.5}
        baseline=self.forecast(seed=1,policy=policy)
        same=self.forecast(seed=2,policy=policy)
        self.assertIsNotNone(compare_runs(self.store,baseline,(same,)).deltas[0].delta)
        other=self.forecast(seed=3,policy={"as_of":END,"threshold":.7})
        with self.assertRaisesRegex(IncompatibleRuns,"Frozen metric policies differ"):
            compare_runs(self.store,baseline,(other,))
        unknown=self.forecast(seed=4)
        report=compare_runs(self.store,baseline,(unknown,))
        self.assertIsNone(report.deltas[0].delta)
        self.assertTrue(any("policy identity unavailable" in warning for warning in report.warnings))

    def test_failed_and_pending_rows_preserved_no_delta_for_unmatched_scored_keys(self):
        baseline=self.forecast(seed=1)
        candidate=self.forecast(seed=2,failure=True,metric_value=.2)
        report=compare_runs(self.store,baseline,(candidate,))
        self.assertIsNone(report.deltas[0].delta)
        self.assertEqual(report.arms[1].metrics[0].value,.2)
        self.assertEqual(report.cohort[0].cells[1].status,"failed")
        self.assertEqual(report.cohort[0].cells[1].reason,"fit_failed")
        self.assertIsNone(report.plot_series[2].points[0].value)
        self.assertTrue(any("scored cohorts differ" in warning for warning in report.warnings))

    def test_failed_run_retained_without_metrics_and_baseline_requires_evidence(self):
        baseline=self.forecast(seed=1)
        failed=self.forecast(seed=2,handler_fail=True)
        report=compare_runs(self.store,baseline,(failed,))
        self.assertEqual(report.arms[1].status,"failed")
        self.assertEqual(report.arms[1].failure_code,"execution_error")
        self.assertEqual(report.arms[1].metrics,())
        self.assertIsNone(report.deltas[0].candidate_value)
        self.assertTrue(all(row.cells[1].status=="failed" for row in report.cohort))
        with self.assertRaises(MissingEvidence):
            compare_runs(self.store,failed,(baseline,))

    def test_expected_cohort_and_labels_and_task_mismatch_rejected(self):
        baseline=self.forecast(seed=1)
        other=self.forecast(seed=2,records=forecast_rows()[:2])
        with self.assertRaisesRegex(IncompatibleRuns,"cohort"):
            compare_runs(self.store,baseline,(other,))
        other=self.forecast(seed=3,actual=.9)
        with self.assertRaisesRegex(IncompatibleRuns,"label"):
            compare_runs(self.store,baseline,(other,))
        other=self.forecast(seed=4,task=replace(TASK,horizon=2))
        with self.assertRaisesRegex(IncompatibleRuns,"Task"):
            compare_runs(self.store,baseline,(other,))
        with self.assertRaises(ComparisonError):
            compare_runs(self.store,baseline,(baseline,))

    def test_corrupt_saved_evidence_fails_read(self):
        baseline=self.forecast(seed=1)
        candidate=self.forecast(seed=2)
        manifest=self.store.read_manifest(candidate.run_id)
        metric=manifest.outputs[0].artifact
        path=self.store.content/metric.kind/f"{metric.digest}.json"
        path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            compare_runs(self.store,baseline,(candidate,))

    def portfolio(self,strategy,*,seed=1,end_equity=1030,fee=1):
        data=DataPlan(ComponentRef("dataset","finthesis/synthetic-bars",VERSION),
                      TimeRange(D,END),(ASSET,),())
        plan=BacktestPlan(data,ComponentRef("strategy",strategy,VERSION,{"asset":ASSET}),
                          (PORTFOLIO,),1000,"USD",fee,0)
        sessions=utc_daily_sessions(D,END)
        replay=ReplayConfig((ASSET,),CALENDAR,D,D,END,END,sessions)
        valuation=tuple(s for s in sessions if D<=s.close_at<END)
        policy=BacktestPolicy(replay,AccountingConfig(ASSET,END,1000,"USD",fee,0),
                              Annualization(CALENDAR,365),"opens","marks")
        execution=compile_plan(spec(plan,seed),self.registry,backtest_policies={"root":policy})
        binding=self.store.put("dataset_binding",DatasetBindingEvidence((DatasetProvenance(
            "dataset:root.bind-data","finthesis/synthetic-bars",VERSION,"1"*64,"2"*64,"3"*64,
            "fixture","MIT",CALENDAR,END),)))
        opens=self.store.put("open_quotes",{"fixture":"same opens"})
        marks=self.store.put("close_marks",{"fixture":"same marks"})
        intents=self.store.put("scheduled_intents",{"fixture":"saved intents"})
        points=(valuation[0].open_at,*(session.close_at for session in valuation))
        records=tuple(EquityRecord(at,at,1000 if i==0 else end_equity,0,0,0,0,0)
                      for i,at in enumerate(points))
        ledger=self.store.put("equity_ledger",EquityEvidence(ASSET,CALENDAR,"USD",END,records))
        cohort=tuple(CohortRecord(ASSET,left,right) for left,right in zip(points,points[1:]))
        metrics=self.store.put("metrics",MetricEvidence("portfolio",cohort,
            (MetricRecord("total_return",(end_equity/1000)-1,"fraction","higher",len(cohort),
                          evaluator_id=PORTFOLIO.id,evaluator_version=VERSION),),
            (ledger,),CALENDAR,currency="USD"))
        outputs={"bind-data":binding,"replay-intents":intents,"simulate-accounting":ledger,"portfolio-metrics":metrics}
        handlers={kind:(lambda stage,values,ctx,ref=ref:{"result":self.store.artifact_value(ref)})
                  for kind,ref in outputs.items()}
        executor=LocalExecutor(self.lifecycle,self.registry,handlers,code_sha256=CODE)
        result=executor.submit(execution,{"dataset:root.bind-data":self.store.artifact_value(binding),
                   "external:open_quotes:opens":self.store.artifact_value(opens),
                   "external:close_marks:marks":self.store.artifact_value(marks)})
        manifest=self.store.publish_run(execution,result.record)
        return RunSelection(manifest.run_id,label=f"portfolio {seed}")

    def test_portfolio_matched_policy_and_roster_saved_plot(self):
        baseline=self.portfolio("reference/cash",seed=1,end_equity=1000)
        candidate=self.portfolio("reference/buy-and-hold",seed=2,end_equity=1020)
        report=compare_runs(self.store,baseline,(candidate,))
        self.assertEqual(report.evidence_kind,"portfolio")
        self.assertAlmostEqual(report.deltas[0].delta,.02)
        self.assertEqual(report.plot_series[1].points[-1].value,1020)
        self.assertEqual(report.plot_series[0].points[0].at,D-DAY)
        self.assertIn("Saved equity",render_svg(report))
        other=self.portfolio("reference/buy-and-hold",seed=3,fee=2)
        with self.assertRaisesRegex(IncompatibleRuns,"policy"):
            compare_runs(self.store,baseline,(other,))

    def test_standalone_portfolio_no_policy_suppresses_delta(self):
        def evaluated(seed,equity):
            records=(EquityRecord(D,D,1000,0,0,0,0,0),
                     EquityRecord(D+DAY,D+DAY,equity,0,0,0,0,0))
            source=self.store.put("equity_ledger",EquityEvidence(ASSET,CALENDAR,"USD",END,records))
            metric=self.store.put("metrics",MetricEvidence("portfolio",(CohortRecord(ASSET,D,D+DAY),),
                (MetricRecord("total_return",equity/1000-1,"fraction","higher",1),),(source,),CALENDAR,currency="USD"))
            execution=compile_plan(spec(EvaluatePlan((PORTFOLIO,),"portfolio",equity="ledger"),seed),self.registry)
            executor=LocalExecutor(self.lifecycle,self.registry,
                {"evaluate":lambda s,v,c:{"result":self.store.artifact_value(metric)}},code_sha256=CODE)
            result=executor.submit(execution,{"external:equity_ledger:ledger":self.store.artifact_value(source)})
            manifest=self.store.publish_run(execution,result.record)
            return RunSelection(manifest.run_id,label=str(seed))
        report=compare_runs(self.store,evaluated(1,1000),(evaluated(2,1200),))
        self.assertIsNone(report.deltas[0].delta)
        self.assertTrue(any("execution policy" in warning for warning in report.warnings))


if __name__=="__main__":
    unittest.main()
