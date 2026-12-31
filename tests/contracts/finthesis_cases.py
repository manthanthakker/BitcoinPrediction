"""Stdlib-only Finthesis conformance cases, invoked with the canonical src path."""

import ast
from importlib.util import resolve_name
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from zoneinfo import ZoneInfo

from finthesis.core.contracts import (
    ComponentManifest, DataRequest, DatasetProvider, DatasetSnapshot,
    DecisionContext, EquityPoint, EvaluationContext, Evaluator, Feature,
    FeatureBatch, InferenceContext, MetricResult, Model, Observation,
    ObservationContext, Prediction, PredictionBatch, SettledLabel, Signal,
    Strategy, Task, TaskDefinition, TaskRequest, TrainableModel, TrainingContext,
)
from finthesis.components.datasets.example import ExampleDataset, MANIFEST as DATA
from finthesis.components.features.example import ExampleFeature, MANIFEST as FEATURE
from finthesis.components.tasks.example import ExampleTask, MANIFEST as TASK
from finthesis.components.models.example import ExampleModel, MANIFEST as MODEL
from finthesis.components.strategies.example import ExampleStrategy, MANIFEST as STRATEGY
from finthesis.components.evaluators.example import ExampleEvaluator, MANIFEST as EVALUATOR


ORIGIN = datetime(2024, 1, 1, tzinfo=timezone.utc)
TARGET = ORIGIN + timedelta(days=1)
SETTLED = TARGET + timedelta(hours=1)
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "finthesis"


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.row = Observation("SYNTH", ORIGIN, ORIGIN, {"close": 100.0})
        self.features = FeatureBatch((self.row,))
        self.task = TaskDefinition(TaskRequest("returns", 1, "utc_day", "crypto_utc"), "point")
        self.label = SettledLabel("SYNTH", ORIGIN, TARGET, SETTLED, 0.01)
        self.request = DataRequest(("SYNTH",), ORIGIN, TARGET, ORIGIN, "crypto_utc")

    def test_snapshot_and_contexts_accept_eligible_records(self):
        self.assertEqual(DatasetSnapshot(self.request, (self.row,)).observations, (self.row,))
        self.assertEqual(ObservationContext(ORIGIN, (self.row,)).observations, (self.row,))
        fit = TrainingContext(SETTLED, self.task, self.features, (self.label,))
        self.assertEqual(fit.labels, (self.label,))
        predict = InferenceContext(ORIGIN, self.task, self.features)
        self.assertEqual(predict.origin_at, ORIGIN)
        self.assertNotIn("labels", {f.name for f in fields(InferenceContext)})
        self.assertEqual(DecisionContext(ORIGIN, self.features).decision_at, ORIGIN)

    def test_records_copy_caller_owned_values_and_sequences(self):
        values = {"close": 100.0}
        row = Observation("SYNTH", ORIGIN, ORIGIN, values)
        values["close"] = 999.0
        self.assertEqual(row.values["close"], 100.0)
        with self.assertRaises(TypeError):
            row.values["close"] = 999.0
        rows = [row]
        batch = FeatureBatch(rows)
        rows.clear()
        self.assertEqual(batch.rows, (row,))
        quantiles = {0.5: 0.01}
        prediction = Prediction("SYNTH", ORIGIN, TARGET, quantiles=quantiles)
        quantiles[0.5] = 99.0
        self.assertEqual(prediction.quantiles[0.5], 0.01)

    def test_strict_temporal_order_for_rows_and_labels(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            Observation("SYNTH", ORIGIN.replace(tzinfo=None), ORIGIN, {})
        with self.assertRaisesRegex(ValueError, "cannot precede"):
            Observation("SYNTH", TARGET, ORIGIN, {})
        with self.assertRaisesRegex(ValueError, "origin_at < target_end <= settled_at"):
            SettledLabel("SYNTH", ORIGIN, TARGET, ORIGIN, 0.01)
        with self.assertRaisesRegex(ValueError, "target_end must follow"):
            Prediction("SYNTH", ORIGIN, ORIGIN, 0.0)

    def test_future_observations_never_enter_point_in_time_contexts(self):
        delayed = Observation("SYNTH", ORIGIN, TARGET, {"close": 100.0})
        future = FeatureBatch((delayed,))
        constructors = (
            lambda: DatasetSnapshot(self.request, (delayed,)),
            lambda: ObservationContext(ORIGIN, (delayed,)),
            lambda: TrainingContext(ORIGIN, self.task, future, ()),
            lambda: InferenceContext(ORIGIN, self.task, future),
            lambda: DecisionContext(ORIGIN, future),
        )
        for construct in constructors:
            with self.subTest(construct=construct):
                with self.assertRaisesRegex(ValueError, "not available"):
                    construct()
        # At its availability boundary the observation may be consumed.
        self.assertEqual(InferenceContext(TARGET, self.task, future).features, future)

    def test_dst_fold_is_ordered_by_instant_not_wall_clock(self):
        ny = ZoneInfo("America/New_York")
        # Clock reads 01:30, then goes back and reads 01:15, 45 minutes later.
        early = datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=0)
        before_repeat = datetime(2024, 11, 3, 1, 45, tzinfo=ny, fold=0)
        late = datetime(2024, 11, 3, 1, 15, tzinfo=ny, fold=1)
        settled = datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=1)
        early_utc = datetime(2024, 11, 3, 5, 30, tzinfo=timezone.utc)
        late_utc = datetime(2024, 11, 3, 6, 15, tzinfo=timezone.utc)
        settled_utc = datetime(2024, 11, 3, 6, 30, tzinfo=timezone.utc)

        row = Observation("SYNTH", early, late, {"close": 100.0})
        self.assertEqual(row.observed_at, early_utc)
        self.assertEqual(row.available_at, late_utc)
        self.assertIs(row.observed_at.tzinfo, timezone.utc)
        with self.assertRaisesRegex(ValueError, "cannot precede"):
            Observation("SYNTH", late, before_repeat, {})

        request = DataRequest(("SYNTH",), early, late, late, "equity")
        self.assertEqual((request.start, request.end, request.as_of), (early_utc, late_utc, late_utc))
        self.assertEqual(DatasetSnapshot(request, (row,)).observations, (row,))
        cutoff_request = DataRequest(("SYNTH",), early, late, before_repeat, "equity")
        with self.assertRaisesRegex(ValueError, "not available"):
            DatasetSnapshot(cutoff_request, (row,))

        features = FeatureBatch((row,))
        for constructor in (
            lambda: ObservationContext(before_repeat, (row,)),
            lambda: TrainingContext(before_repeat, self.task, features, ()),
            lambda: InferenceContext(before_repeat, self.task, features),
            lambda: DecisionContext(before_repeat, features),
        ):
            with self.subTest(constructor=constructor):
                with self.assertRaisesRegex(ValueError, "not available"):
                    constructor()
        self.assertEqual(ObservationContext(late, (row,)).as_of, late_utc)
        self.assertEqual(DecisionContext(late, features).decision_at, late_utc)
        self.assertEqual(InferenceContext(late, self.task, features).origin_at, late_utc)

        label = SettledLabel("SYNTH", early, late, settled, 0.1)
        self.assertEqual((label.origin_at, label.target_end, label.settled_at),
                         (early_utc, late_utc, settled_utc))
        with self.assertRaisesRegex(ValueError, "not settled"):
            TrainingContext(before_repeat, self.task, FeatureBatch(()), (label,))
        self.assertEqual(TrainingContext(settled, self.task, features, (label,)).cutoff, settled_utc)
        prediction = Prediction("SYNTH", early, late, 0.1)
        self.assertEqual((prediction.origin_at, prediction.target_end), (early_utc, late_utc))
        with self.assertRaisesRegex(ValueError, "target has not matured"):
            EvaluationContext(before_repeat, predictions=PredictionBatch((prediction,)))
        with self.assertRaisesRegex(ValueError, "not settled"):
            EvaluationContext(before_repeat, labels=(label,))
        self.assertEqual(EvaluationContext(settled, labels=(label,)).as_of, settled_utc)
        self.assertEqual(Signal("SYNTH", late, 0.5).decision_at, late_utc)
        self.assertEqual(EquityPoint(late, 100.0, 0.0, 0.0).at, late_utc)

    def test_snapshot_limits_asset_and_requested_interval(self):
        other = Observation("OTHER", ORIGIN, ORIGIN, {})
        outside = Observation("SYNTH", ORIGIN - timedelta(days=1), ORIGIN, {})
        with self.assertRaisesRegex(ValueError, "not requested"):
            DatasetSnapshot(self.request, (other,))
        with self.assertRaisesRegex(ValueError, "outside"):
            DatasetSnapshot(self.request, (outside,))

    def test_labels_are_unavailable_until_settlement(self):
        with self.assertRaisesRegex(ValueError, "not settled"):
            TrainingContext(TARGET, self.task, self.features, (self.label,))
        with self.assertRaisesRegex(ValueError, "not settled"):
            EvaluationContext(TARGET, labels=(self.label,))
        self.assertEqual(EvaluationContext(SETTLED, labels=(self.label,)).labels, (self.label,))

    def test_evaluation_evidence_is_matured_and_point_in_time(self):
        forecasts = PredictionBatch((Prediction("SYNTH", ORIGIN, TARGET, 0.02),))
        point = EquityPoint(TARGET, 101.0, 0.25, 0.01)
        with self.assertRaisesRegex(ValueError, "target has not matured"):
            EvaluationContext(ORIGIN, predictions=forecasts)
        with self.assertRaisesRegex(ValueError, "Equity evidence follows"):
            EvaluationContext(ORIGIN, equity=(point,))
        self.assertEqual(
            EvaluationContext(SETTLED, predictions=forecasts, labels=(self.label,)).predictions,
            forecasts,
        )
        self.assertEqual(EvaluationContext(TARGET, equity=(point,)).equity, (point,))
        self.assertEqual(MetricResult({"mae": 1.0}).values["mae"], 1.0)
        self.assertEqual(Signal("SYNTH", ORIGIN, 1.0).target_weight, 1.0)


class ComponentTests(unittest.TestCase):
    def test_example_manifest_and_protocol_shapes(self):
        examples = (
            (DATA, "dataset", ExampleDataset(), DatasetProvider),
            (FEATURE, "feature", ExampleFeature(), Feature),
            (TASK, "task", ExampleTask(), Task),
            (MODEL, "model", ExampleModel(), Model),
            (STRATEGY, "strategy", ExampleStrategy(), Strategy),
            (EVALUATOR, "evaluator", ExampleEvaluator(), Evaluator),
        )
        ids = []
        for manifest, family, example, contract in examples:
            with self.subTest(family=family):
                self.assertIsInstance(manifest, ComponentManifest)
                self.assertEqual(manifest.family, family)
                self.assertIsInstance(example, contract)
                self.assertTrue(manifest.id and manifest.version and manifest.license)
                self.assertFalse(manifest.network_required)
                self.assertEqual(manifest.dependencies, ())
                ids.append(manifest.id)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertIsInstance(ExampleModel(), TrainableModel)

    def test_manifest_copies_caller_owned_capabilities_and_dependencies(self):
        capabilities = ["point"]
        dependencies = ["optional-model"]
        manifest = ComponentManifest(
            "example/model", "model", "0.1.0", "stub", "MIT",
            capabilities=capabilities, dependencies=dependencies,
        )
        capabilities.append("probability")
        dependencies.clear()
        self.assertEqual(manifest.capabilities, ("point",))
        self.assertEqual(manifest.dependencies, ("optional-model",))

    def test_inference_only_model_needs_no_fit(self):
        class InferenceOnly:
            def predict(self, state: None, context: InferenceContext) -> PredictionBatch:
                return PredictionBatch(())

        self.assertIsInstance(InferenceOnly(), Model)
        self.assertNotIsInstance(InferenceOnly(), TrainableModel)

    def test_examples_are_explicitly_incomplete_not_fake_results(self):
        task_request = TaskRequest("returns", 1, "utc_day", "crypto_utc")
        task = TaskDefinition(task_request, "point")
        batch = FeatureBatch(())
        calls = (
            lambda: ExampleDataset().snapshot(DataRequest(("SYNTH",), ORIGIN, TARGET, ORIGIN, "crypto_utc")),
            lambda: ExampleFeature().transform(ObservationContext(ORIGIN, ())),
            lambda: ExampleTask().define(task_request),
            lambda: ExampleModel().fit(TrainingContext(ORIGIN, task, batch, ())),
            lambda: ExampleModel().predict(None, InferenceContext(ORIGIN, task, batch)),
            lambda: ExampleStrategy().signal(DecisionContext(ORIGIN, batch)),
            lambda: ExampleEvaluator().evaluate(EvaluationContext(ORIGIN)),
        )
        for call in calls:
            with self.subTest(call=call):
                with self.assertRaises(NotImplementedError):
                    call()


def import_targets(source: str, package: str) -> tuple[str, ...]:
    """Resolve relative import syntax as well as absolute internal imports."""
    targets = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets.extend(name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            base = resolve_name("." * node.level + module, package) if node.level else module
            # An import from a parent package can directly reach a prohibited
            # submodule: from finthesis import engine, from .. import models.
            if base in {"finthesis", "finthesis.core", "finthesis.components"}:
                targets.extend(f"{base}.{alias.name}" for alias in node.names)
            else:
                targets.append(base)
    return tuple(targets)


def inside(target: str, boundary: str) -> bool:
    return target == boundary or target.startswith(boundary + ".")


def component_import_allowed(target: str, family: str | None) -> bool:
    if inside(target, "src.finthesis"):
        return False  # Noncanonical import must not bypass the boundary.
    if not inside(target, "finthesis"):
        return True  # A model/provider may use its own external dependencies.
    return target in ("finthesis.core.contracts", "finthesis.core.label_contracts") or (
        family is not None and inside(target, family)
    )


def package_for(path: Path) -> str:
    return ".".join(("finthesis", *path.relative_to(SRC).parts[:-1]))


class ImportBoundaryTests(unittest.TestCase):
    def test_core_imports_only_stdlib_or_its_own_modules(self):
        for path in (SRC / "core").rglob("*.py"):
            for target in import_targets(path.read_text(), package_for(path)):
                self.assertTrue(
                    inside(target, "finthesis.core") or target.split(".")[0] in sys.stdlib_module_names,
                    f"{path}: forbidden core dependency {target}",
                )

    def test_all_component_python_files_respect_public_contract_boundary(self):
        components = SRC / "components"
        for path in components.rglob("*.py"):
            parts = path.relative_to(components).parts
            own_family = f"finthesis.components.{parts[0]}" if len(parts) > 1 else None
            for target in import_targets(path.read_text(), package_for(path)):
                self.assertTrue(component_import_allowed(target, own_family),
                                f"{path}: forbidden internal dependency {target}")

    def test_import_boundary_resolves_relative_imports_and_parent_aliases(self):
        package = "finthesis.components.models"
        allowed = (
            "import numpy",
            "from datetime import datetime",
            "from ...core.contracts import Model",
            "from finthesis.core import contracts",
            "from finthesis.core.label_contracts import LabelTask",
            "from .helpers import state",
            "from .. import models",
        )
        denied = (
            "import finthesis.engine",
            "from finthesis import experiences",
            "from ...engine.runtime import plan",
            "from ... import engine",
            "from .. import datasets",
            "from finthesis.core.registry import Registry",
            "from src.finthesis.engine import executor",
        )
        for snippet in allowed:
            with self.subTest(snippet=snippet):
                self.assertTrue(all(component_import_allowed(target, package)
                                    for target in import_targets(snippet, package)))
        for snippet in denied:
            with self.subTest(snippet=snippet):
                self.assertFalse(all(component_import_allowed(target, package)
                                     for target in import_targets(snippet, package)))


if __name__ == "__main__":
    unittest.main()
