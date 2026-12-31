"""Preregistered local experiments with real execution and artifact manifests."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from finthesis.components.evaluators import ReturnErrors
from finthesis.core.catalog import builtin_registry
from finthesis.core.hypothesis import ArmRole,CohortKey
from finthesis.core.research_spec import (
    BenchmarkPlan,Budget,ComponentRef,EvaluatePlan,HypothesisPlan,ResearchSpec,TaskPlan,
)
from finthesis.engine.artifacts.records import LabelEvidence,PredictionEvidence
from finthesis.engine.artifacts.store import ArtifactStore
from finthesis.engine.evaluation.hypothesis import (
    ExecutionBinding,RunLink,freeze_protocol,read_protocol,finalize_hypothesis,persist_hypothesis_result,read_hypothesis_result,
)
from finthesis.engine.evaluation.independent import (
    EvaluationPolicy,ForecastEvaluationHandler,paired_evaluation,persist_paired_report,
)
from finthesis.engine.runtime.executor import LocalExecutor,LocalRunStore
from finthesis.engine.runtime.planner import compile_plan
from tests.contracts.independent_evaluation_cases import TASK,at,pred,label


class HypothesisTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store=ArtifactStore(Path(temp.name)/"artifacts")
        self.lifecycle=LocalRunStore(Path(temp.name)/"runs")
        self.registry=builtin_registry()
        self.policy=EvaluationPolicy(at(10),bootstrap_resamples=100,minimum_origins=4)
        self.sequence=0
        self.handler=ForecastEvaluationHandler(self.store,self.policy,"a"*64,ReturnErrors())

    def prepare(self, values=(.25,.1875,.125), *, failed_prediction=False, threshold=.03125,
                minimum_matched_fraction=1., require_interval=True, cohort_count=6):
        self.sequence+=1
        labels=self.store.put("settled_labels",LabelEvidence(TASK,self.policy.as_of,tuple(label(i,.125) for i in range(6))))
        specs=[]
        inputs={"external:settled_labels:labels":self.store.artifact_value(labels)}
        for index,value in enumerate(values):
            logical=f"pred-{index}"
            rows=tuple(pred(i,None,status="failed",reason="fixture failed") if failed_prediction and index==1 and i==0
                       else pred(i,value) for i in range(6))
            ref=self.store.put("predictions",PredictionEvidence(TASK,"custom/model","1.0.0",rows))
            inputs[f"external:predictions:{logical}"]=self.store.artifact_value(ref)
            task=TaskPlan(ComponentRef("task",TASK.id,TASK.version),1,"utc_day","close")
            spec=ResearchSpec(self.policy.as_of,"UTC","utc_daily",self.sequence*10+index,Budget(20,1,0,False),
                EvaluatePlan((ComponentRef("evaluator","reference/return-errors","0.1.0"),),"forecast",logical,"labels",task))
            specs.append(spec)
        group=BenchmarkPlan(tuple(specs),specs[0].fingerprint())
        hypothesis=HypothesisPlan("Improve held-out MAE",group,specs[1].fingerprint(),"mae","lower",threshold)
        root=replace(specs[0],budget=Budget(60,1,0,False),plan=hypothesis)
        plan=compile_plan(root,self.registry)
        specs=plan.spec.plan.benchmark.experiments
        roles=tuple(ArmRole(s.fingerprint(),role,role) for s,role in zip(specs,("baseline","candidate","placebo")))
        children={s.fingerprint():compile_plan(s,self.registry) for s in specs}
        bindings={key:ExecutionBinding(child,{name:inputs[name].digest for name in child.required_input_digests()},
                                       self.handler.runtime_sha256) for key,child in children.items()}
        group_binding=ExecutionBinding(plan,{name:value.digest for name,value in inputs.items()},self.handler.runtime_sha256)
        cohort=tuple(CohortKey("BTC-USD",at(i),at(i+1)) for i in range(cohort_count))
        options=dict(evaluation_policy=self.policy,separate_bindings=bindings,
                     minimum_matched_fraction=minimum_matched_fraction,require_interval=require_interval)
        return group_binding,roles,cohort,options,inputs

    def execute(self,prepared,*,failed_arm=None):
        binding,roles,cohort,options,inputs=prepared
        refs=[]
        links=[]
        for index,arm in enumerate(roles):
            child=options["separate_bindings"][arm.spec_sha256].plan
            def handler(stage,values,context):
                if index==failed_arm:
                    raise RuntimeError("fixture failure")
                return self.handler(stage,values,context)
            executor=LocalExecutor(self.lifecycle,self.registry,{"evaluate":handler},
                                   code_sha256=self.handler.runtime_sha256)
            result=executor.submit(child,{key:inputs[key] for key in child.required_input_digests()})
            manifest=self.store.publish_run(child,result.record)
            refs.append(next((out.artifact for out in manifest.outputs if out.artifact.kind=="metrics"),None))
            paired=None
            if index and refs[0] and refs[index]:
                paired=persist_paired_report(self.store,paired_evaluation(self.store,refs[0],refs[index],self.policy))
            links.append(RunLink(arm.spec_sha256,manifest.attempt,paired))
        return tuple(links)

    def freeze(self,prepared):
        binding,roles,cohort,options,_=prepared
        return freeze_protocol(self.store,binding,roles,cohort,**options)

    def test_positive_and_placebo_not_selected(self):
        prepared=self.prepare()
        # No model, evaluation, data read or outcome inspection while freezing.
        with patch.object(self.store,"read",side_effect=AssertionError("unexpected read")):
            protocol_ref=self.freeze(prepared)
        protocol=read_protocol(self.store,protocol_ref)
        self.assertEqual(protocol,protocol.from_dict(protocol.to_dict()))
        self.assertEqual(protocol.fingerprint(),protocol.from_dict(protocol.to_dict()).fingerprint())
        links=self.execute(prepared)
        report=finalize_hypothesis(self.store,protocol_ref,links)
        self.assertEqual(report.outcome,"supported")
        self.assertAlmostEqual(report.arms[1].improvement,.0625)
        self.assertAlmostEqual(report.arms[1].interval_low,.0625)
        self.assertAlmostEqual(report.arms[2].improvement,.125)
        self.assertTrue(any("placebo" in warning for warning in report.warnings))
        with self.assertRaisesRegex(ValueError,"first terminal attempt"):
            replace(links[1],attempt=2)
        forged=self.store.read(links[1].paired_report)
        for metric in forged["metrics"]:
            metric["ci_low"]=-10
            metric["ci_high"]=10
        fake_ref=self.store.put("comparison",forged)
        with self.assertRaisesRegex(ValueError,"differs from verified"):
            finalize_hypothesis(self.store,protocol_ref,(links[0],replace(links[1],paired_report=fake_ref),links[2]))
        artifact=persist_hypothesis_result(self.store,protocol_ref,links)
        self.assertEqual(artifact,persist_hypothesis_result(self.store,protocol_ref,tuple(reversed(links))))
        self.assertEqual(read_hypothesis_result(self.store,artifact),report)
        forged=self.store.read(artifact)
        forged["result"]["outcome"]="not_supported"
        with self.assertRaisesRegex(ValueError,"not the immutable protocol decision"):
            read_hypothesis_result(self.store,self.store.put("hypothesis_report",forged))

    def test_failed_null_and_incomplete_preserved(self):
        prepared=self.prepare(values=(.25,.25,.125))
        ref=self.freeze(prepared)
        links=self.execute(prepared)
        self.assertEqual(finalize_hypothesis(self.store,ref,links).outcome,"not_supported")
        prepared=self.prepare(values=(.375,.1875,.125))
        ref=self.freeze(prepared)
        links=self.execute(prepared,failed_arm=1)
        result=finalize_hypothesis(self.store,ref,links)
        self.assertEqual(result.outcome,"failed")
        self.assertEqual(result.arms[1].status,"failed")
        self.assertEqual(dict(result.arms[1].status_counts),{"failed":6})
        prepared=self.prepare(values=(.5,.1875,.125),failed_prediction=True)
        ref=self.freeze(prepared)
        result=finalize_hypothesis(self.store,ref,self.execute(prepared))
        self.assertEqual(result.outcome,"inconclusive")
        self.assertEqual(result.arms[1].matched_count,5)
        self.assertEqual(dict(result.arms[1].status_counts)["failed"],1)

    def test_late_protocol_bad_cohort_and_wrong_pair_rejected(self):
        prepared=self.prepare()
        links=self.execute(prepared)
        ref=self.freeze(prepared)
        with self.assertRaisesRegex(ValueError,"before preregistration"):
            finalize_hypothesis(self.store,ref,links)
        prepared=self.prepare(values=(.625,.1875,.125),cohort_count=5)
        ref=self.freeze(prepared)
        with self.assertRaisesRegex(ValueError,"frozen expected roster"):
            finalize_hypothesis(self.store,ref,self.execute(prepared))
        prepared=self.prepare(values=(.75,.1875,.125))
        ref=self.freeze(prepared)
        links=self.execute(prepared)
        with self.assertRaisesRegex(ValueError,"Paired evidence differs"):
            finalize_hypothesis(self.store,ref,(links[0],replace(links[1],paired_report=links[2].paired_report),links[2]))

    def test_group_attempt_not_double_counted(self):
        binding,roles,cohort,options,inputs=self.prepare()
        ref=freeze_protocol(self.store,binding,roles,cohort,evaluation_policy=self.policy)
        def collector(stage,values,context):
            # The collector is not authoritative for the final outcome.
            output=self.store.put(stage.outputs[0].kind,{"fixture":"collector"})
            return {"result":self.store.artifact_value(output)}
        executor=LocalExecutor(self.lifecycle,self.registry,
            {"evaluate":self.handler,"benchmark-collect":collector,"hypothesis-report":collector},
            code_sha256=self.handler.runtime_sha256)
        result=executor.submit(binding.plan,inputs)
        manifest=self.store.publish_run(binding.plan,result.record)
        self.assertEqual(manifest.status,"succeeded")
        metrics=[out.artifact for out in manifest.outputs if out.artifact.kind=="metrics"]
        links=[]
        for index,arm in enumerate(roles):
            paired=None if index==0 else persist_paired_report(self.store,
                paired_evaluation(self.store,metrics[0],metrics[index],self.policy))
            links.append(RunLink(arm.spec_sha256,manifest.attempt,paired))
        report=finalize_hypothesis(self.store,ref,links)
        self.assertEqual(report.outcome,"supported")
        self.assertEqual(report.elapsed_seconds,manifest.record.total_elapsed_seconds)
        self.assertEqual({row.run_id for row in report.arms},{manifest.run_id})

    def test_required_interval_and_descriptive_threshold(self):
        # Removing paired evidence never allows a forecast result to be promoted.
        prepared=self.prepare(require_interval=False)
        ref=self.freeze(prepared)
        links=self.execute(prepared)
        self.assertEqual(finalize_hypothesis(self.store,ref,links).outcome,"descriptively_supported")
        links=(links[0],replace(links[1],paired_report=None),links[2])
        with self.assertRaisesRegex(ValueError,"paired evidence required"):
            finalize_hypothesis(self.store,ref,links)

    def test_roles_and_inputs_and_policy_frozen(self):
        binding,roles,cohort,options,_=self.prepare()
        with self.assertRaisesRegex(ValueError,"Roles"):
            freeze_protocol(self.store,binding,(roles[0],replace(roles[1],role="placebo"),roles[2]),cohort,**options)
        changed=dict(options["separate_bindings"])
        candidate=changed[roles[1].spec_sha256]
        digests=dict(candidate.input_digests)
        digests[next(iter(digests))]="b"*64
        changed[roles[1].spec_sha256]=replace(candidate,input_digests=digests)
        with self.assertRaisesRegex(ValueError,"input identity"):
            freeze_protocol(self.store,binding,roles,cohort,**{**options,"separate_bindings":changed})
        with self.assertRaisesRegex(ValueError,"cutoff"):
            freeze_protocol(self.store,binding,roles,cohort,**{**options,"evaluation_policy":replace(self.policy,as_of=at(9))})


if __name__=="__main__":
    unittest.main()
