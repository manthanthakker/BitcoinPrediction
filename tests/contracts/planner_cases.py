"""Plan compiler tests; no plugin execution or mutable input resolution."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import sys
import unittest
from unittest.mock import patch

from examples.qqq_sma.run import CALENDAR, DELAY, generate_fixture, make_policy, make_spec
from finthesis.components.datasets.local import SessionCalendar
from finthesis.core.catalog import BUILTIN_CATALOG, builtin_registry
from finthesis.core.contracts import ComponentManifest
from finthesis.core.registry import Compatibility, ComponentDescriptor, Registry
from finthesis.core.research_spec import (
    BenchmarkPlan, Budget, ComponentRef, DataPlan, EvaluatePlan, HypothesisPlan,
    InferPlan, ResearchSpec, TaskPlan, TimeRange, TrainPlan,
)
from finthesis.engine.runtime.planner import (
    ArtifactPort, BacktestPolicy, ResolvedPlugin, Stage, StageInput, compile_plan, validate_graph,
)

START = datetime(2024, 1, 2, tzinfo=timezone.utc)
END = START + timedelta(days=10)
VERSION = "0.1.0"
BUDGET = Budget(60, 1, 0, False)


def ref(kind, identifier, parameters=None):
    return ComponentRef(kind, identifier, VERSION, parameters or {})


DATA = DataPlan(ref("dataset", "finthesis/synthetic-bars"), TimeRange(START, END),
                ("BTC-USD",), ())
TASK = TaskPlan(ref("task", "finthesis/log-return"), 1, "utc_day", "close")
PERSISTENCE = ref("model", "finthesis/persistence")
MEAN = ref("model", "finthesis/historical-mean")
EVALUATOR = ref("evaluator", "reference/return-errors")


def spec(plan, budget=BUDGET, metadata=None):
    return ResearchSpec(END, "UTC", "utc_daily", 42, budget, plan, metadata=metadata or {})


def qqq():
    fixture = generate_fixture()
    policy = make_policy(fixture)
    calendar = SessionCalendar(CALENDAR, fixture.sessions[0].open_at,
                               fixture.sessions[-1].close_at+DELAY+timedelta(seconds=1),
                               tuple(session.close_at for session in fixture.sessions), DELAY)
    benchmark = make_spec(policy, calendar)
    binding = BacktestPolicy(policy.replay, policy.accounting, policy.annualization,
                             "opens.csv", "marks.csv")
    return benchmark, binding


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.registry = builtin_registry()

    def test_qqq_backtest_no_training_and_explicit_evidence_separation(self):
        benchmark, binding = qqq()
        plan = compile_plan(benchmark, self.registry,
                            backtest_policies={f"arm-{i:03d}": binding for i in range(3)})
        self.assertEqual(len(plan.stages), 13)
        self.assertEqual([stage.kind for stage in plan.stages[:4]],
                         ["bind-data", "replay-intents", "simulate-accounting", "portfolio-metrics"])
        self.assertFalse(any(stage.kind in ("prepare-features", "settle-labels", "fit-model", "predict")
                             for stage in plan.stages))
        replay, account = plan.stages[1:3]
        self.assertEqual([value.port.kind for value in replay.inputs], ["dataset_binding"])
        self.assertEqual([value.port.kind for value in account.inputs],
                         ["scheduled_intents", "open_quotes", "close_marks"])
        self.assertEqual(account.dependencies, ("arm-000.replay-intents",))
        self.assertEqual(plan.stages[-1].outputs[0].kind, "comparison")
        self.assertEqual(len(plan.backtest_policies), 3)
        self.assertEqual(plan.required_input_digests(), (
            "dataset:arm-000.bind-data", "dataset:arm-001.bind-data", "dataset:arm-002.bind-data",
            "external:close_marks:marks.csv", "external:open_quotes:opens.csv",
        ))
        self.assertIn("dependencies", json.loads(plan.canonical_json())["stages"][2])
        self.assertEqual(plan.spec.kind, "benchmark")

    def test_backtest_policy_required_scope_and_cost_agreement(self):
        benchmark, binding = qqq()
        child = benchmark.plan.experiments[0]
        with self.assertRaisesRegex(ValueError, "BacktestPolicy required"):
            compile_plan(child, self.registry)
        plan = compile_plan(child, self.registry, backtest_policies={"root": binding})
        self.assertEqual(len(plan.stages), 4)
        mismatched = replace(binding, accounting=replace(binding.accounting, fee_bps=1))
        with self.assertRaisesRegex(ValueError, "costs"):
            compile_plan(child, self.registry, backtest_policies={"root": mismatched})
        mismatched = replace(binding, annualization=replace(binding.annualization, calendar="other"))
        with self.assertRaisesRegex(ValueError, "scope"):
            compile_plan(child, self.registry, backtest_policies={"root": mismatched})
        with self.assertRaisesRegex(ValueError, "Unused"):
            compile_plan(child, self.registry, backtest_policies={"root": binding, "extra": binding})
        with self.assertRaises(ValueError):
            replace(binding, open_quotes_ref="")
        with self.assertRaises(ValueError):
            replace(binding, corporate_actions_ref="actions.csv")

    def test_reject_same_type_cross_arm_and_changed_plugin_config(self):
        benchmark, binding = qqq()
        policies = {f"arm-{i:03d}": binding for i in range(3)}
        plan = compile_plan(benchmark, self.registry, backtest_policies=policies)
        # These changes preserve artifact types, topological order and stage
        # kind/signature, but change semantic wiring.
        changed = list(plan.stages)
        replay = changed[5]
        changed[5] = replace(replay, inputs=(replace(replay.inputs[0], producer="arm-000.bind-data"),))
        with self.assertRaisesRegex(ValueError, "bindings or component refs"):
            replace(plan, stages=tuple(changed))
        changed = list(plan.stages)
        replay = changed[1]
        wrong_strategy = replace(replay.plugins[-1], parameters={"unmatched": 1})
        changed[1] = replace(replay, plugins=replay.plugins[:-1]+(wrong_strategy,))
        with self.assertRaisesRegex(ValueError, "bindings or component refs"):
            replace(plan, stages=tuple(changed))
        changed = list(plan.stages)
        account = changed[2]
        changed[2] = replace(account, inputs=(account.inputs[0], replace(account.inputs[1], external_ref="other.csv"),
                                             account.inputs[2]))
        with self.assertRaisesRegex(ValueError, "bindings or component refs"):
            replace(plan, stages=tuple(changed))
        changed = list(plan.stages)
        collector = changed[-1]
        changed[-1] = replace(collector, inputs=(collector.inputs[0],
                                                 replace(collector.inputs[1], producer="arm-000.portfolio-metrics"),
                                                 collector.inputs[2]))
        with self.assertRaisesRegex(ValueError, "bindings or component refs"):
            replace(plan, stages=tuple(changed))
        extra = ResolvedPlugin("model", "custom/unmatched", "0.1.0", "a"*64)
        with self.assertRaisesRegex(ValueError, "Resolved plugin set"):
            replace(plan, plugins=plan.plugins+(extra,))
        with self.assertRaisesRegex(ValueError, "unresolved"):
            replace(plan, plugins=plan.plugins[1:])
        plan.verify_registry(self.registry)
        tampered = replace(plan, plugins=(replace(plan.plugins[0], descriptor_sha256="a"*64),)+plan.plugins[1:])
        with self.assertRaisesRegex(ValueError, "descriptor changed"):
            tampered.verify_registry(self.registry)

    def test_registry_revalidation_rejects_structurally_consistent_unvalidated_spec(self):
        original = spec(InferPlan(DATA, TASK, PERSISTENCE, "offline"))
        plan = compile_plan(original, self.registry)
        wrong_model = replace(PERSISTENCE, parameters={"unexpected": True})
        forged_spec = replace(plan.spec, plan=replace(plan.spec.plan, model=wrong_model))
        forged = replace(plan, spec=forged_spec,
                         stages=plan.stages[:-1]+(replace(plan.stages[-1], plugins=(wrong_model,)),))
        with self.assertRaisesRegex(ValueError, "failed validation"):
            forged.verify_registry(self.registry)

    def test_hypothesis_requires_matched_policy_and_unmatched_benchmark_is_collection(self):
        benchmark, binding = qqq()
        group = benchmark.plan
        hypothesis = HypothesisPlan("SMA returns", group, group.experiments[0].fingerprint(),
                                    "total_return", "higher", .01)
        hyp = replace(benchmark, plan=hypothesis)
        policies = {f"arm-{i:03d}": binding for i in range(3)}
        compiled = compile_plan(hyp, self.registry, backtest_policies=policies)
        self.assertEqual(compiled.stages[-1].kind, "hypothesis-report")
        changed = dict(policies)
        changed["arm-001"] = replace(binding, annualization=replace(binding.annualization, periods_per_year=260))
        with self.assertRaisesRegex(ValueError, "policies must match"):
            compile_plan(hyp, self.registry, backtest_policies=changed)
        collection = compile_plan(benchmark, self.registry, backtest_policies=changed)
        self.assertEqual(collection.stages[-1].outputs[0].kind, "benchmark_collection")
        # Cost-sensitive plans still cannot be silently compared as one
        # hypothesis, even if each policy agrees with its own leaf spec.
        baseline = group.experiments[1]
        cost_variant = replace(baseline, plan=replace(baseline.plan, fee_bps=20))
        altered_group = replace(group, experiments=(group.experiments[0], cost_variant, group.experiments[2]),
                                baseline=cost_variant.fingerprint())
        altered_hyp = replace(hyp, plan=replace(hypothesis, benchmark=altered_group))
        changed["arm-001"] = replace(binding, accounting=replace(binding.accounting, fee_bps=20))
        with self.assertRaisesRegex(ValueError, "policies must match"):
            compile_plan(altered_hyp, self.registry, backtest_policies=changed)

    def test_train_infer_stage_separation_and_checkpoint_dependencies(self):
        train = compile_plan(spec(TrainPlan(DATA, TASK, MEAN)), self.registry)
        self.assertEqual([stage.kind for stage in train.stages],
                         ["bind-data", "prepare-features", "settle-labels", "fit-model"])
        self.assertEqual(train.stages[-1].dependencies, ("root.prepare-features", "root.settle-labels"))
        self.assertEqual(train.stages[-1].outputs[0].kind, "checkpoint")
        zero = compile_plan(spec(InferPlan(DATA, TASK, PERSISTENCE, "offline")), self.registry)
        self.assertEqual([stage.kind for stage in zero.stages], ["bind-data", "inference-context", "predict"])
        self.assertFalse(any(binding.port.kind == "settled_labels" for stage in zero.stages for binding in stage.inputs))
        fitted = compile_plan(spec(InferPlan(DATA, TASK, MEAN, "offline", "checkpoint-1")), self.registry)
        self.assertEqual(fitted.stages[-1].inputs[1].digest_key, "external:checkpoint:checkpoint-1")
        with self.assertRaisesRegex(ValueError, "validation"):
            compile_plan(spec(InferPlan(DATA, TASK, MEAN, "offline")), self.registry)
        with self.assertRaisesRegex(ValueError, "validation"):
            compile_plan(spec(TrainPlan(DATA, TASK, PERSISTENCE)), self.registry)

    def test_evaluation_and_hypothesis_only_use_declared_evidence(self):
        a = spec(EvaluatePlan((EVALUATOR,), "forecast", "prediction-a", "labels", TASK))
        b = spec(EvaluatePlan((EVALUATOR,), "forecast", "prediction-b", "labels", TASK))
        group = BenchmarkPlan((a, b), a.fingerprint())
        hypothesis = HypothesisPlan("Reduce MAE", group, b.fingerprint(), "mae", "lower", .01)
        compiled = compile_plan(spec(hypothesis, Budget(120, 1, 0, False)), self.registry)
        self.assertEqual([stage.kind for stage in compiled.stages],
                         ["evaluate", "evaluate", "benchmark-collect", "hypothesis-report"])
        self.assertEqual(compiled.required_input_digests(), (
            "external:predictions:prediction-a", "external:predictions:prediction-b", "external:settled_labels:labels"))
        portfolio = ref("evaluator", "reference/portfolio-scores", {"period": "day", "currency": "USD"})
        ledger = compile_plan(spec(EvaluatePlan((portfolio,), "portfolio", equity="ledger")), self.registry)
        self.assertEqual(len(ledger.stages), 1)
        self.assertEqual(ledger.stages[0].inputs[0].port.kind, "equity_ledger")

    def test_inference_benchmark_collects_not_fabricates_metric_evidence(self):
        a = spec(InferPlan(DATA, TASK, PERSISTENCE, "offline"))
        b = spec(InferPlan(DATA, TASK, MEAN, "offline", "checkpoint"))
        group = BenchmarkPlan((a, b), a.fingerprint())
        compiled = compile_plan(spec(group, Budget(120, 1, 0, False)), self.registry)
        self.assertEqual(compiled.stages[-1].outputs[0].kind, "benchmark_collection")
        self.assertFalse(any(stage.kind == "evaluate" for stage in compiled.stages))
        with self.assertRaisesRegex(ValueError, "metric-bearing"):
            compile_plan(spec(HypothesisPlan("Improvement", group, b.fingerprint(), "mae", "lower", .01),
                              Budget(120, 1, 0, False)), self.registry)

    def test_equivalent_normalized_specs_have_same_plan_fingerprint(self):
        rng = ref("model", "finthesis/random-forest", {"feature_fields": ["close"]})
        explicit = replace(rng, parameters={"seed": 42, "feature_fields": ["close"]})
        a = spec(TrainPlan(DATA, TASK, rng), metadata={"created": "first"})
        b = spec(TrainPlan(DATA, TASK, explicit), metadata={"created": "later"})
        first = compile_plan(a, self.registry)
        second = compile_plan(b, self.registry)
        self.assertEqual(first.fingerprint(), second.fingerprint())
        self.assertEqual(first.canonical_json(), second.canonical_json())
        self.assertNotEqual(first.fingerprint(), compile_plan(replace(a, seed=43), self.registry).fingerprint())
        self.assertEqual(first.spec.metadata, {})
        descriptors = tuple(replace(d, manifest=replace(d.manifest, description="New declared metadata"))
                            if d.manifest.id == rng.id else d for d in BUILTIN_CATALOG)
        changed = compile_plan(a, Registry(descriptors))
        self.assertNotEqual(first.fingerprint(), changed.fingerprint())

    def test_idempotency_requires_exact_runtime_inputs(self):
        plan = compile_plan(spec(InferPlan(DATA, TASK, MEAN, "offline", "checkpoint")), self.registry)
        digests = {key: "a"*64 for key in plan.required_input_digests()}
        key = plan.idempotency_key(digests, code_sha256="c"*64)
        self.assertEqual(key, plan.idempotency_key(dict(reversed(list(digests.items()))), code_sha256="c"*64))
        updated = dict(digests)
        updated["dataset:root.bind-data"] = "b"*64
        self.assertNotEqual(key, plan.idempotency_key(updated, code_sha256="c"*64))
        self.assertNotEqual(key, plan.idempotency_key(digests, code_sha256="d"*64))
        with self.assertRaisesRegex(ValueError, "code SHA-256"):
            plan.idempotency_key(digests, code_sha256="mutable-branch")
        with self.assertRaisesRegex(ValueError, "exact"):
            plan.idempotency_key({}, code_sha256="c"*64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            plan.idempotency_key(dict.fromkeys(digests, "dataset.csv"), code_sha256="c"*64)

    def test_invalid_graph_dependencies_artifacts_and_workflow(self):
        plan = compile_plan(spec(InferPlan(DATA, TASK, PERSISTENCE, "offline")), self.registry)
        data, context, predict = plan.stages
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_graph((data, data))
        with self.assertRaisesRegex(ValueError, "forward"):
            validate_graph((context, data, predict))
        wrong = replace(context, inputs=(replace(context.inputs[0], output="unknown"),))
        with self.assertRaisesRegex(ValueError, "type or output"):
            validate_graph((data, wrong, predict))
        with self.assertRaisesRegex(ValueError, "artifact ports"):
            replace(predict, outputs=(ArtifactPort("result", "equity_ledger"),))
        with self.assertRaisesRegex(ValueError, "both producer"):
            StageInput(ArtifactPort("context", "inference_context"), context.id, "result", "other")
        with self.assertRaisesRegex(ValueError, "workflow"):
            replace(plan, stages=(data,))

    def test_metadata_only_compilation_does_not_load_new_components(self):
        registry = builtin_registry()
        registry.register(ComponentDescriptor(
            ComponentManifest("custom/feature", "feature", VERSION, "Custom", "MIT"),
            "never_import_this_module:Feature",
            compatibility=Compatibility(required_fields=("close",), provided_fields=("custom",)),
        ))
        data = replace(DATA, features=(ref("feature", "custom/feature"),))
        model = ref("model", "finthesis/random-forest", {"feature_fields": ["custom"]})
        with patch("finthesis.components.datasets.local.FileBars.__init__", side_effect=AssertionError("file read")), \
             patch("finthesis.components.models.random_forest.RandomForest.fit", side_effect=AssertionError("fit")):
            plan = compile_plan(spec(InferPlan(data, TASK, model, "offline", "checkpoint")), registry)
        self.assertIn("custom/feature", {plugin.id for plugin in plan.plugins})
        self.assertNotIn("never_import_this_module", sys.modules)

    def test_policy_hash_is_canonical_for_decimal_spelling(self):
        _, binding = qqq()
        first = binding.fingerprint()
        alternate = replace(binding, accounting=replace(binding.accounting, fee_bps=Decimal("10.000")))
        self.assertEqual(first, alternate.fingerprint())
        changed = replace(binding, open_quotes_ref="other-quotes")
        self.assertNotEqual(first, changed.fingerprint())


if __name__ == "__main__":
    unittest.main()
