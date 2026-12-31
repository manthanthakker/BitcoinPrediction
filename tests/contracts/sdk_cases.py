"""SDK is a real executable facade sharing all reviewed local stages."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.qqq_sma.run import generate_fixture,make_policy,make_spec,run_reference,CALENDAR,SOURCE_REVISION,DELAY
from finthesis.components.datasets.local import FileBars,SessionCalendar,SyntheticBars
from finthesis.engine.backtest.metrics import valuation_sessions
from finthesis.sdk import (ResearchClient, SDKError, RunSelection, BacktestPolicy, TrainPlan, InferPlan,
                           EvaluatePlan, ResearchSpec, Budget, ComponentRef, EvaluationPolicy, HypothesisPlan, ArmRole, RunLink, to_jsonable)
from tests.contracts.train_infer_cases import DATA,TASK,MEAN,PERSIST,day,policy


def output(submission,kind,scope="root"):
    return next(item.artifact for item in submission.manifest.outputs
                if item.stage_id.startswith(scope+".") and item.artifact.kind==kind)


class SDKCases(unittest.TestCase):
    def test_group_reference_qqq_and_saved_comparison(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            reference=run_reference(root/"direct")
            fixture=generate_fixture()
            p=make_policy(fixture)
            calendar=SessionCalendar(CALENDAR,fixture.sessions[0].open_at,fixture.sessions[-1].close_at+DELAY+timedelta(seconds=1),
                                     tuple(s.close_at for s in fixture.sessions),DELAY)
            benchmark_spec=make_spec(p,calendar)
            benchmark=benchmark_spec.plan
            spec=replace(benchmark_spec,plan=HypothesisPlan("Synthetic SMA 150 vs buy and hold",benchmark,
                                  benchmark.experiments[0].fingerprint(),"total_return","higher",0.0))
            client=ResearchClient.local(root/"sdk",code_sha256="a"*64)
            self.assertTrue(client.discover("model"))
            self.assertEqual(client.describe("reference/sma-long-cash")["id"],"reference/sma-long-cash")
            self.assertTrue(client.validate(spec).valid)
            sessions=valuation_sessions(p.replay)
            opens=client.put_artifact("open_quotes",tuple(q for q in fixture.opens if q.at in {s.open_at for s in sessions}))
            marks=client.put_artifact("close_marks",tuple(q for q in fixture.marks if q.at in {s.close_at for s in sessions}))
            bp=BacktestPolicy(p.replay,p.accounting,p.annualization,opens.digest,marks.digest)
            compiled=client.plan(spec,backtest_policies={f"arm-{i:03d}":bp for i in range(3)})
            provider=FileBars(root/"direct"/"bars.csv",source_revision=SOURCE_REVISION,license="MIT",
                              volume_unit="synthetic shares",price_unit="USD/share",calendar=calendar)
            from finthesis.engine.backtest.handlers import resolve_replay_snapshots,persist_replay_binding
            children=compiled.spec.plan.benchmark.experiments
            snapshots=resolve_replay_snapshots(provider,bp,children[0])
            inputs={f"external:open_quotes:{opens.digest}":opens,f"external:close_marks:{marks.digest}":marks}
            # One causal source snapshot cohort reused exactly across all arms.
            for i in range(3):
                scope=f"arm-{i:03d}"
                inputs[f"dataset:{scope}.bind-data"]=persist_replay_binding(client.artifacts,compiled,scope,snapshots)
            from finthesis.core.hypothesis import CohortKey
            from finthesis.engine.evaluation.hypothesis import read_hypothesis_result, read_protocol
            from finthesis.engine.evaluation.policies import portfolio_metric_policy_sha256
            roles=tuple(ArmRole(child.fingerprint(),role,label) for child,role,label in
                        zip(children,("candidate","baseline","ablation"),("SMA","Buy and hold","Cash")))
            instants=(sessions[0].open_at,*(session.close_at for session in sessions))
            cohort=tuple(CohortKey(bp.accounting.asset,left,right) for left,right in zip(instants,instants[1:]))
            with self.assertRaises(SDKError):
                client.freeze_hypothesis(compiled,inputs,roles,cohort[:-1],require_interval=False)
            # Same portfolio policy but a changed evaluator recipe cannot be
            # frozen with otherwise matched arms and cohort.
            altered_evaluator=replace(children[2].plan.evaluators[0],parameters={
                **children[2].plan.evaluators[0].parameters,"period":"different session"})
            altered=replace(children[2],plan=replace(children[2].plan,evaluators=(altered_evaluator,)))
            changed_benchmark=replace(compiled.spec.plan.benchmark,experiments=(*children[:2],altered))
            changed=client.plan(replace(compiled.spec,plan=replace(compiled.spec.plan,benchmark=changed_benchmark)),
                                backtest_policies={f"arm-{i:03d}":bp for i in range(3)})
            from finthesis.engine.evaluation.hypothesis import ExecutionBinding, freeze_protocol
            with self.assertRaisesRegex(ValueError,"metric policies differ"):
                freeze_protocol(client.artifacts,ExecutionBinding(changed,{k:v.digest for k,v in inputs.items()},
                                client.executor.code_sha256),roles,cohort,require_interval=False)
            protocol=client.freeze_hypothesis(compiled,inputs,roles,cohort,require_interval=False)
            frozen=read_protocol(client.artifacts,protocol)
            self.assertEqual(frozen.evaluation_policy_sha256,portfolio_metric_policy_sha256(children[0].plan,bp))
            submission=client.submit(compiled,inputs)
            self.assertEqual(submission.record.status,"succeeded",submission.record)
            for i,arm in enumerate((reference.candidate,reference.buy_and_hold,reference.cash)):
                record=client.get_artifact(output(submission,"metrics",f"arm-{i:03d}"))
                values={m.name:m.value for m in record.metrics}
                for name,value in arm.report.metrics.items():
                    self.assertEqual(values[name],value)
            collection=client.get_artifact(output(submission,"comparison"))
            self.assertEqual(collection["status"],"collected-not-compared")
            provisional=client.get_artifact(output(submission,"hypothesis_report"))
            self.assertEqual(provisional["status"],"pending-preregistered-finalization")
            finalized=client.finalize_hypothesis(protocol,tuple(RunLink(child.fingerprint(),1) for child in children))
            decision=read_hypothesis_result(client.artifacts,finalized)
            self.assertIn(decision.outcome,("descriptively_supported","not_supported"))
            self.assertIn("no statistical claim",decision.reason)
            self.assertEqual(decision.arms[0].matched_count,len(cohort))
            self.assertIsNone(decision.arms[0].interval_low)
            rid=submission.record.run_id
            base=RunSelection(rid,scope="arm-001",label="Buy and hold")
            candidate=RunSelection(rid,scope="arm-000",label="SMA 150")
            cash=RunSelection(rid,scope="arm-002",label="Cash")
            report=client.compare(base,(candidate,cash))
            self.assertTrue(report.deltas)
            self.assertIn("<svg",client.report(base,(candidate,cash)))
            self.assertTrue(client.submit(compiled,inputs).reused)
            self.assertEqual(client.status(rid),submission.record)
            self.assertEqual(client.list_artifacts(rid),submission.manifest)
            with self.assertRaises(SDKError) as error:
                client.submit(compiled,{**inputs,f"external:open_quotes:{opens.digest}":marks})
            self.assertEqual(error.exception.code,"invalid_binding")
            # Portfolio evaluate delegates to existing reference evaluator.
            equity=output(submission,"equity_ledger","arm-000")
            evaluate=replace(children[0],plan=EvaluatePlan(
                children[0].plan.evaluators,"portfolio",equity=equity.digest))
            run=client.submit(client.plan(evaluate),{f"external:equity_ledger:{equity.digest}":equity})
            self.assertEqual(run.record.status,"succeeded",run.record)
            values={m.name:m.value for m in client.get_artifact(output(run,"metrics")).metrics}
            self.assertEqual(values["total_return"],reference.candidate.report.metrics["total_return"])

    def test_registered_quantile_forecast_evaluation(self):
        from finthesis.engine.artifacts.records import TaskIdentity,PredictionEvidence,PredictionRecord,LabelEvidence,LabelRecord
        from finthesis.sdk import TaskPlan
        with TemporaryDirectory() as folder:
            policy=EvaluationPolicy(day(50),quantile_levels=(.1,.5,.9),coverage_bounds=(.1,.9))
            client=ResearchClient.local(folder,code_sha256="d"*64,evaluation_policy=policy)
            task=TaskPlan(ComponentRef("task","finthesis/log-return-quantiles","0.1.0"),1,"utc_day","close")
            identity=TaskIdentity(task.component.id,task.component.version,1,"utc_day","utc_daily","quantile","close")
            prediction=PredictionRecord("BTC-USD",day(40),day(41),quantiles=((.1,-.02),(.5,.01),(.9,.03)))
            pred=client.put_artifact("predictions",PredictionEvidence(identity,"finthesis/chronos2-zero-shot","0.1.0",(prediction,)))
            labels=client.put_artifact("settled_labels",LabelEvidence(identity,policy.as_of,
                                 (LabelRecord("BTC-USD",day(40),day(41),day(41),.015),)))
            evaluator=ComponentRef("evaluator","reference/quantile-scores","0.1.0",
                                    {"quantile_levels":[.1,.5,.9],"coverage_bounds":[.1,.9]})
            leaf=EvaluatePlan((evaluator,),"forecast",pred.digest,labels.digest,task)
            spec=ResearchSpec(policy.as_of,"UTC","utc_daily",42,Budget(60,1,0,False),leaf)
            self.assertTrue(client.validate(spec).valid)
            plan=client.plan(spec)
            resolved={f"external:predictions:{pred.digest}":pred,f"external:settled_labels:{labels.digest}":labels}
            run=client.submit(plan,resolved)
            self.assertEqual(run.record.status,"succeeded",run.record)
            evidence=client.get_artifact(output(run,"metrics"))
            metrics={m.name:m for m in evidence.metrics}
            self.assertIn("approx_crps",metrics)
            self.assertAlmostEqual(metrics["coverage_error"].value,.2)
            self.assertEqual(metrics["mean_pinball"].unit,"log return")
            self.assertEqual(metrics["approx_crps"].sample_count,1)
            wrong=replace(evaluator,parameters={"quantile_levels":[.2,.5,.8],"coverage_bounds":[.2,.8]})
            bad=client.submit(client.plan(replace(spec,plan=replace(leaf,evaluators=(wrong,)))),resolved)
            self.assertEqual(bad.record.status,"failed")

    def test_train_restore_inference_evaluate_and_consistent_errors(self):
        with TemporaryDirectory() as folder:
            client=ResearchClient.local(folder,code_sha256="b"*64,evaluation_policy=EvaluationPolicy(day(50)))
            budget=Budget(60,1,0,False)
            train=ResearchSpec(day(50),"UTC","utc_daily",42,budget,TrainPlan(DATA,TASK,MEAN))
            plan=client.plan(train)
            binding=client.bind_forecast(plan,"root",SyntheticBars(),policy())
            trained=client.submit(plan,{"dataset:root.bind-data":binding})
            self.assertEqual(trained.record.status,"succeeded",trained.record)
            checkpoint=output(trained,"checkpoint")
            labels=output(trained,"settled_labels")
            infer=replace(train,plan=InferPlan(DATA,TASK,MEAN,"offline",checkpoint.digest))
            ip=client.plan(infer)
            ib=client.bind_forecast(ip,"root",SyntheticBars(),policy(False))
            predicted=client.submit(ip,{"dataset:root.bind-data":ib,f"external:checkpoint:{checkpoint.digest}":checkpoint})
            self.assertEqual(predicted.record.status,"succeeded",predicted.record)
            pred=output(predicted,"predictions")
            task=ComponentRef("evaluator","reference/return-errors","0.1.0")
            evaluated=replace(train,plan=EvaluatePlan((task,),"forecast",pred.digest,labels.digest,TASK))
            ep=client.plan(evaluated)
            run=client.submit(ep,{f"external:predictions:{pred.digest}":pred,f"external:settled_labels:{labels.digest}":labels})
            self.assertEqual(run.record.status,"succeeded",run.record)
            metrics=client.get_artifact(output(run,"metrics"))
            self.assertTrue(all(row.sample_count==2 for row in metrics.metrics))
            self.assertEqual(client.cancel(run.record.run_id).status,"succeeded")
            with self.assertRaises(SDKError) as error:client.status("f"*64)
            self.assertEqual(error.exception.code,"unknown_run")
            with self.assertRaises(SDKError) as error:client.describe("unknown")
            self.assertEqual(error.exception.code,"unknown_component")
            self.assertEqual(to_jsonable(metrics)["evidence_kind"],"forecast")
