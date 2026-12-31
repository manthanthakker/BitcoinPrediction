"""Independent scoring, matched uncertainty and sealed cutoff regressions."""

from dataclasses import replace
from datetime import datetime,timedelta,timezone
from math import log,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from finthesis.components.evaluators import DirectionScores,ReturnErrors
from finthesis.engine.artifacts.records import (
    LabelEvidence,LabelRecord,PredictionEvidence,PredictionRecord,TaskIdentity,
)
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.evaluation.independent import (
    EvaluationPolicy,ForecastEvaluationHandler,evaluate_forecast,evaluation_runtime_sha256,
    paired_evaluation,persist_paired_report,persist_evaluation_report,read_paired_report,read_run_resources,
)

D=datetime(2024,1,1,tzinfo=timezone.utc)
DAY=timedelta(days=1)
TASK=TaskIdentity("finthesis/log-return","0.1.0",1,"utc_day","utc_daily","point","close")
PROB=TaskIdentity("finthesis/direction-up","0.1.0",1,"utc_day","utc_daily","probability","close")
QUANT=TaskIdentity("finthesis/log-return","0.1.0",1,"utc_day","utc_daily","quantile","close")
MODEL="custom/model"
VERSION="1.0.0"


def at(i): return D+i*DAY


def pred(i,value,asset="BTC-USD",status="ok",reason=None):
    return PredictionRecord(asset,at(i),at(i+1),status,value,reason=reason)


def label(i,value,asset="BTC-USD",delay=0):
    return LabelRecord(asset,at(i),at(i+1),at(i+1+delay),value)


class IndependentEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store=ArtifactStore(Path(self.temp.name))
        self.policy=EvaluationPolicy(at(10),bootstrap_seed=17,bootstrap_resamples=100,minimum_origins=4)

    def refs(self,predictions,labels,task=TASK,model=MODEL,policy=None):
        policy=policy or self.policy
        p=self.store.put("predictions",PredictionEvidence(task,model,VERSION,tuple(predictions)))
        l=self.store.put("settled_labels",LabelEvidence(task,policy.as_of,tuple(labels)))
        return p,l

    def evaluate(self,predictions,labels,task=TASK,model=MODEL,policy=None,reference=None):
        policy=policy or self.policy
        p,l=self.refs(predictions,labels,task,model,policy)
        return evaluate_forecast(self.store,p,l,policy,reference_evaluator=reference)

    def test_golden_log_return_bps_and_failed_pending_outcomes(self):
        report=self.evaluate((pred(0,.01),pred(1,.04),pred(2,None,status="failed",reason="fit failed"),pred(3,.2)),
                             (label(0,.02),label(1,.02),label(2,.03)),reference=ReturnErrors())
        evidence=self.store.read_record(report.metric_ref)
        metrics={m.name:m for m in evidence.metrics}
        self.assertAlmostEqual(metrics["mae"].value,.015)
        self.assertAlmostEqual(metrics["rmse"].value,sqrt((.0001+.0004)/2))
        self.assertAlmostEqual(metrics["mae_bps"].value,150)
        self.assertEqual(metrics["mae_bps"].sample_count,2)
        self.assertEqual(report.expected_count,4)
        self.assertEqual(report.scored_count,2)
        self.assertEqual(dict(report.status_counts),{"ok":2,"failed":1,"skipped":0,"pending":1})
        self.assertEqual([r.status for r in evidence.cohort],["ok","ok","failed","pending"])
        self.assertEqual(evidence.policy_sha256,self.policy.fingerprint())
        self.assertIsNone(report.resources)
        persisted=persist_evaluation_report(self.store,report)
        self.assertEqual(self.store.read(persisted)["report"]["scored_count"],2)
        for forged in (replace(report,scored_count=4),replace(report,expected_count=1),
                       replace(report,status_counts=(("ok",4),)),replace(report,mean_interval_width=1.0)):
            with self.assertRaisesRegex(ValueError,"differs from verified"):
                persist_evaluation_report(self.store,forged)

    def test_probability_scores_and_reference_policy_mismatch(self):
        predictions=(pred(0,.8),pred(1,.1))
        labels=(label(0,1),label(1,0))
        report=self.evaluate(predictions,labels,PROB,reference=DirectionScores())
        metrics={m.name:m.value for m in self.store.read_record(report.metric_ref).metrics}
        self.assertAlmostEqual(metrics["brier"],.025)
        self.assertAlmostEqual(metrics["log_loss"],(-log(.8)-log(.9))/2)
        self.assertEqual(metrics["direction_accuracy"],1)
        with self.assertRaisesRegex(ValueError,"configuration differs"):
            self.evaluate(predictions,labels,PROB,reference=DirectionScores(threshold=.4))

    def test_quantile_pinball_approx_crps_and_empirical_coverage(self):
        policy=replace(self.policy,quantile_levels=(.25,.75),coverage_bounds=(.25,.75))
        p=PredictionRecord("BTC-USD",D,D+DAY,quantiles=((.25,1),(.75,3)))
        report=self.evaluate((p,),(label(0,2),),QUANT,policy=policy)
        metrics={m.name:m.value for m in self.store.read_record(report.metric_ref).metrics}
        self.assertAlmostEqual(metrics["pinball_0.25"],.25)
        self.assertAlmostEqual(metrics["pinball_0.75"],.25)
        self.assertAlmostEqual(metrics["mean_pinball"],.25)
        self.assertAlmostEqual(metrics["approx_crps"],.375)
        self.assertAlmostEqual(metrics["coverage_error"],.5)
        self.assertEqual(report.empirical_coverage,1)
        self.assertEqual(report.nominal_coverage,.5)
        self.assertEqual(report.mean_interval_width,2)
        self.assertTrue(any("Approximate CRPS" in w for w in report.warnings))
        wrong=replace(p,quantiles=((.1,1),(.9,3)))
        with self.assertRaisesRegex(ValueError,"grid differs"):
            self.evaluate((wrong,),(label(0,2),),QUANT,policy=policy)

    def test_cutoff_and_task_identity_mismatch_no_hidden_labels(self):
        p,l=self.refs((pred(0,.1),),(label(0,.2),))
        with self.assertRaisesRegex(ValueError,"exactly equal"):
            evaluate_forecast(self.store,p,l,replace(self.policy,as_of=at(9)))
        other=self.store.put("settled_labels",LabelEvidence(replace(TASK,parameters={"custom":1}),
                            self.policy.as_of,(label(0,.2),)))
        with self.assertRaisesRegex(ValueError,"task/version"):
            evaluate_forecast(self.store,p,other,self.policy)
        future=self.store.put("predictions",PredictionEvidence(TASK,MODEL,VERSION,(pred(11,.1),)))
        with self.assertRaisesRegex(ValueError,"origin exceeds"):
            evaluate_forecast(self.store,future,l,self.policy)
        with self.assertRaisesRegex(ValueError,"block length"):
            replace(self.policy,block_length=1).check_task(replace(TASK,horizon=2))

    def test_paired_cluster_bootstrap_reproducible_and_negative_results_retained(self):
        labels=tuple(label(i,.10,asset) for i in range(6) for asset in ("A","B"))
        baseline=tuple(pred(i,.12,asset) for i in range(6) for asset in ("A","B"))
        candidate=tuple(pred(i,.11,asset) if (i,asset)!=(3,"A") else
                        pred(i,None,asset,status="failed",reason="model failed")
                        for i in range(6) for asset in ("A","B"))
        base=self.evaluate(baseline,labels,model="custom/base")
        cand=self.evaluate(candidate,labels,model="custom/candidate")
        report=paired_evaluation(self.store,base.metric_ref,cand.metric_ref,self.policy)
        repeated=paired_evaluation(self.store,base.metric_ref,cand.metric_ref,self.policy)
        self.assertEqual(report,repeated)
        self.assertEqual(report.expected_count,12)
        self.assertEqual(report.matched_count,11)
        self.assertEqual(report.origin_count,6)
        mae=next(m for m in report.metrics if m.name=="mae")
        self.assertAlmostEqual(mae.delta,-.01)
        self.assertAlmostEqual(mae.improvement,.01)
        self.assertAlmostEqual(mae.ci_low,-.01)
        self.assertAlmostEqual(mae.ci_high,-.01)
        reversed_report=paired_evaluation(self.store,cand.metric_ref,base.metric_ref,self.policy)
        reverse=next(m for m in reversed_report.metrics if m.name=="mae")
        self.assertLess(reverse.improvement,0)
        self.assertEqual(report.matched_cohort_sha256,reversed_report.matched_cohort_sha256)
        persisted=persist_paired_report(self.store,report)
        self.assertEqual(self.store.read(persisted)["matched_count"],11)
        self.assertEqual(read_paired_report(self.store,persisted),report)
        forged=replace(report,metrics=tuple(replace(m,ci_low=-100.,ci_high=100.) for m in report.metrics))
        with self.assertRaisesRegex(ValueError,"differs from verified"):
            persist_paired_report(self.store,forged)
        # A forged comparison that bypasses the typed persistence API must
        # still have its full-roster metric data validated by the read path.
        full=paired_evaluation(self.store,base.metric_ref,base.metric_ref,self.policy)
        f=replace(full,metrics=tuple(replace(m,baseline=100.,candidate=100.,delta=0.,improvement=0.)
                                    for m in full.metrics))
        forged_ref=self.store.put("comparison",f.to_dict())
        with self.assertRaisesRegex(ValueError,"single-arm metrics"):
            read_paired_report(self.store,forged_ref)

    def test_constant_decimal_bootstrap_percentile_is_monotone(self):
        labels=tuple(label(i,.10) for i in range(6))
        base=self.evaluate(tuple(pred(i,.16) for i in range(6)),labels)
        cand=self.evaluate(tuple(pred(i,.11) for i in range(6)),labels)
        report=paired_evaluation(self.store,base.metric_ref,cand.metric_ref,self.policy)
        for metric in report.metrics:
            self.assertLessEqual(metric.ci_low,metric.ci_high)
        self.assertEqual(read_paired_report(self.store,persist_paired_report(self.store,report)),report)

    def test_missing_and_small_pairs_no_uncertainty_or_fabricated_metrics(self):
        labels=(label(0,.1),label(1,.1))
        a=self.evaluate((pred(0,.2),pred(1,.2)),labels)
        b=self.evaluate((pred(0,.3),pred(1,None,status="skipped",reason="not scored")),labels)
        report=paired_evaluation(self.store,a.metric_ref,b.metric_ref,self.policy)
        mae=next(m for m in report.metrics if m.name=="mae")
        self.assertEqual(report.matched_count,1)
        self.assertIsNone(mae.ci_low)
        self.assertIn("Insufficient",mae.uncertainty_reason)
        c=self.evaluate((pred(0,None,status="failed",reason="fit failed"),pred(1,None,status="skipped",reason="not run")),labels)
        report=paired_evaluation(self.store,a.metric_ref,c.metric_ref,self.policy)
        self.assertEqual(report.matched_count,0)
        self.assertTrue(all(m.delta is None and m.ci_low is None for m in report.metrics))
        metrics=self.store.read_record(c.metric_ref).metrics
        self.assertTrue(all(m.value is None and m.sample_count==0 for m in metrics))

    def test_executor_stage_policy_identity_and_failed_resource_evidence(self):
        from finthesis.core.catalog import builtin_registry
        from finthesis.core.research_spec import Budget,ComponentRef,EvaluatePlan,ResearchSpec,TaskPlan
        from finthesis.engine.runtime.executor import LocalExecutor,LocalRunStore
        from finthesis.engine.runtime.planner import compile_plan
        registry=builtin_registry()
        p,l=self.refs((pred(0,.1),pred(1,.2)),(label(0,.2),label(1,.1)))
        task=TaskPlan(ComponentRef("task",TASK.id,TASK.version),1,"utc_day","close")
        evaluator=ComponentRef("evaluator","reference/return-errors","0.1.0")
        spec=ResearchSpec(self.policy.as_of,"UTC","utc_daily",42,Budget(60,1,0,False),
                          EvaluatePlan((evaluator,),"forecast","pred","labels",task))
        plan=compile_plan(spec,registry)
        inputs={"external:predictions:pred":self.store.artifact_value(p),
                "external:settled_labels:labels":self.store.artifact_value(l)}
        lifecycle=LocalRunStore(Path(self.temp.name)/"lifecycle")
        handler=ForecastEvaluationHandler(self.store,self.policy,"a"*64,ReturnErrors())
        executor=LocalExecutor(lifecycle,registry,{"evaluate":handler},code_sha256=handler.runtime_sha256)
        result=executor.submit(plan,inputs)
        self.assertEqual(result.record.status,"succeeded",result.error)
        manifest=self.store.publish_run(plan,result.record)
        self.assertEqual(self.store.read_record(manifest.outputs[0].artifact).policy_sha256,
                         self.policy.fingerprint())
        other_policy=replace(self.policy,bootstrap_seed=18)
        other=ForecastEvaluationHandler(self.store,other_policy,"a"*64,ReturnErrors())
        self.assertNotEqual(other.runtime_sha256,handler.runtime_sha256)
        stale=LocalExecutor(lifecycle,registry,{"evaluate":other},code_sha256="b"*64)
        failure=stale.submit(plan,inputs)
        self.assertEqual(failure.record.status,"failed")
        self.store.publish_run(plan,failure.record)
        usage=read_run_resources(self.store,failure.record.run_id)
        self.assertEqual(usage.failed_attempts,1)
        self.assertEqual(usage.status,"failed")
        self.assertIsNone(usage.prediction_stage_seconds)
        self.assertEqual(usage.charged_cents,0)

    def test_policy_and_expected_roster_pairing_errors(self):
        labels=(label(0,.1),label(1,.1))
        a=self.evaluate((pred(0,.2),pred(1,.2)),labels)
        policy=replace(self.policy,bootstrap_seed=9)
        b=self.evaluate((pred(0,.3),pred(1,.3)),labels,policy=policy)
        with self.assertRaisesRegex(ValueError,"metric policy differs"):
            paired_evaluation(self.store,a.metric_ref,b.metric_ref,self.policy)
        c=self.evaluate((pred(0,.3),),labels)
        with self.assertRaisesRegex(ValueError,"rosters differ"):
            paired_evaluation(self.store,a.metric_ref,c.metric_ref,self.policy)
        d=self.evaluate((pred(0,.2),pred(1,.2)),(label(0,.2),label(1,.1)))
        with self.assertRaisesRegex(ValueError,"identical tasks and immutable label"):
            paired_evaluation(self.store,a.metric_ref,d.metric_ref,self.policy)
        evidence=self.store.read_record(a.metric_ref)
        with self.assertRaisesRegex(ValueError,"policy digest"):
            replace(evidence,policy_sha256="0"*64)


if __name__=="__main__":
    unittest.main()
