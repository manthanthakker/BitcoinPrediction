"""Model adapter tests; the forest tests need only the pinned sklearn extra."""

from datetime import datetime, timedelta, timezone
from math import isfinite
import unittest

from finthesis.components.models.baselines import HistoricalMean, MeanState, Persistence
from finthesis.components.models.random_forest import ForestState, RandomForest
from finthesis.core.contracts import (
    FeatureBatch, InferenceContext, Model, Observation, SettledLabel,
    TaskDefinition, TaskRequest, TrainableModel, TrainingContext,
)

START = datetime(2024, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)
RETURN = TaskDefinition(TaskRequest("finthesis/log-return", 1, "utc_day", "utc_daily"), "point")
DIRECTION = TaskDefinition(TaskRequest("finthesis/direction-up", 1, "utc_day", "utc_daily"), "probability")


def sample(task=RETURN, asset="A", values=None):
    values = values or [float(i % 2) for i in range(12)]
    rows = tuple(Observation(asset, START + i * DAY, START + i * DAY, {"x": float(i)})
                 for i in range(len(values)))
    labels = tuple(SettledLabel(asset, START + i * DAY, START + (i + 1) * DAY,
                                START + (i + 1) * DAY, value)
                   for i, value in enumerate(values))
    return TrainingContext(START + len(values) * DAY, task, FeatureBatch(rows), labels)


def inference(context, asset="A", value=3.0):
    end = context.cutoff + DAY
    row = Observation(asset, context.cutoff, context.cutoff, {"x": value})
    return InferenceContext(context.cutoff, context.task, FeatureBatch((row,)), {asset: end})


class BaselineTests(unittest.TestCase):
    def test_persistence_and_mean_have_distinct_pinned_semantics(self):
        for task, neutral in ((RETURN, 0.0), (DIRECTION, 0.5)):
            context = sample(task, values=[1.0, 1.0, 0.0])
            infer = inference(context)
            self.assertFalse(hasattr(infer, "labels"))
            persistence = Persistence()
            self.assertIsInstance(persistence, Model)
            self.assertNotIsInstance(persistence, TrainableModel)
            output = persistence.predict(None, infer).rows[0]
            self.assertEqual(output.value, neutral)
            self.assertEqual((output.asset, output.origin_at, output.target_end),
                             ("A", infer.origin_at, infer.target_ends["A"]))
            model = HistoricalMean()
            self.assertIsInstance(model, TrainableModel)
            self.assertAlmostEqual(model.predict(model.fit(context), infer).rows[0].value, 2 / 3)

    def test_target_mapping_is_immutable_utc_and_future(self):
        ends = {"A": START + DAY}
        context = InferenceContext(START, RETURN, FeatureBatch(()), ends)
        ends["A"] = START
        self.assertEqual(context.target_ends["A"], START + DAY)
        with self.assertRaises(TypeError):
            context.target_ends["A"] = START
        for bad in (START, START - DAY, datetime(2024, 1, 2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                InferenceContext(START, RETURN, FeatureBatch(()), {"A": bad})
        with self.assertRaisesRegex(ValueError, "target_ends"):
            Persistence().predict(None, InferenceContext(START, RETURN, FeatureBatch(())))
        row = Observation("B", START, START, {"x": 1.0})
        with self.assertRaisesRegex(ValueError, "Missing explicit"):
            Persistence().predict(None, InferenceContext(START, RETURN, FeatureBatch((row,)), {"A": START + DAY}))

    def test_mean_multiasset_unseen_and_state_cutoff(self):
        a, b = sample(values=[1.0, 3.0]), sample(asset="B", values=[10.0, 20.0])
        ctx = TrainingContext(a.cutoff, RETURN, FeatureBatch(a.features.rows + b.features.rows),
                              a.labels + b.labels)
        model = HistoricalMean()
        state = model.fit(ctx)
        ends = {"B": a.cutoff + DAY, "A": a.cutoff + DAY}
        infer = InferenceContext(a.cutoff, RETURN, FeatureBatch(()), ends)
        self.assertEqual([(row.asset, row.value) for row in model.predict(state, infer).rows],
                         [("A", 2.0), ("B", 15.0)])
        with self.assertRaisesRegex(ValueError, "No settled history"):
            model.predict(state, inference(ctx, asset="Z"))
        with self.assertRaisesRegex(ValueError, "cutoff follows"):
            model.predict(state, InferenceContext(START, RETURN, FeatureBatch(()), {"A": START + DAY}))
        with self.assertRaisesRegex(ValueError, "does not match"):
            model.predict(state, inference(sample(DIRECTION, values=[0.0, 1.0])))

    def test_unsupported_nonfinite_and_empty_inputs(self):
        task = TaskDefinition(TaskRequest("other/task", 1, "utc_day", "utc_daily"), "point")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            Persistence().predict(None, InferenceContext(START, task, FeatureBatch(()), {"A": START + DAY}))
        with self.assertRaisesRegex(ValueError, "No settled"):
            HistoricalMean().fit(TrainingContext(START, RETURN, FeatureBatch(()), ()))
        for value in (float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                HistoricalMean().fit(sample(values=[value]))
        with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
            HistoricalMean().fit(sample(DIRECTION, values=[0.5]))
        state = MeanState(RETURN, START, {"A": float("inf")})
        with self.assertRaisesRegex(ValueError, "prediction"):
            HistoricalMean().predict(state, InferenceContext(START, RETURN, FeatureBatch(()), {"A": START + DAY}))
        state = MeanState(DIRECTION, START, {"A": 2.0})
        with self.assertRaisesRegex(ValueError, "Probability"):
            HistoricalMean().predict(state, InferenceContext(START, DIRECTION, FeatureBatch(()), {"A": START + DAY}))


class ForestTests(unittest.TestCase):
    def test_deterministic_fit_predict_and_schema(self):
        for task in (RETURN, DIRECTION):
            with self.subTest(task=task):
                ctx = sample(task)
                model = RandomForest(("x",))
                self.assertEqual(model.metadata.feature_fields, ("x",))
                self.assertIn("scikit-learn==1.6.1", model.metadata.manifest.dependencies)
                state1 = model.fit(ctx)
                state2 = model.fit(ctx)
                result1 = model.predict(state1, inference(ctx))
                result2 = model.predict(state2, inference(ctx))
                self.assertEqual(result1.rows, result2.rows)
                self.assertTrue(isfinite(result1.rows[0].value))
                self.assertEqual(result1.rows[0].target_end, ctx.cutoff + DAY)
                if task.output_kind == "probability":
                    self.assertTrue(0.0 <= result1.rows[0].value <= 1.0)
                self.assertEqual(state1.estimator.n_jobs, 1)

    def test_single_class_probabilities(self):
        model = RandomForest(("x",))
        for label in (0.0, 1.0):
            ctx = sample(DIRECTION, values=[label] * 6)
            self.assertEqual(model.predict(model.fit(ctx), inference(ctx)).rows[0].value, label)

    def test_late_features_not_available_at_label_origin(self):
        ctx = sample(values=[0.0, 1.0])
        late = Observation("A", START, START+DAY, {"x": 999.0})
        updated = TrainingContext(ctx.cutoff, RETURN, FeatureBatch((late, ctx.features.rows[1])), ctx.labels)
        with self.assertRaisesRegex(ValueError, "No feature observation available"):
            RandomForest(("x",)).fit(updated)

    def test_late_feature_value_cannot_influence_earlier_training_vector(self):
        ctx = sample(values=[0.0, 1.0, 2.0, 3.0])
        # A fifth row is delivered at cutoff, after every label origin.
        late = Observation("A", ctx.cutoff, ctx.cutoff, {"x": 1e9})
        updated = TrainingContext(ctx.cutoff, RETURN, FeatureBatch(ctx.features.rows + (late,)), ctx.labels)
        model = RandomForest(("x",))
        self.assertEqual(model.predict(model.fit(ctx), inference(ctx)),
                         model.predict(model.fit(updated), inference(ctx)))

    def test_wrong_state_missing_features_invalid_prediction(self):
        ctx, model = sample(), RandomForest(("x",))
        with self.assertRaisesRegex(ValueError, "Missing required feature"):
            RandomForest(("unknown",)).fit(ctx)
        with self.assertRaisesRegex(ValueError, "finite"):
            model.predict(model.fit(ctx), inference(ctx, value=float("inf")))
        with self.assertRaisesRegex(ValueError, "configuration"):
            RandomForest(("x",), seed=43).predict(model.fit(ctx), inference(ctx))
        with self.assertRaisesRegex(ValueError, "fitted ForestState"):
            model.predict(None, inference(ctx))

        class BrokenForest:
            def predict(self, matrix):
                return [float("nan")] * len(matrix)

        state = ForestState(RETURN, ctx.cutoff, ("x",), 42, BrokenForest())
        with self.assertRaisesRegex(ValueError, "finite"):
            model.predict(state, inference(ctx))

    def test_duplicate_features_and_config_rejected(self):
        for fields in ((), ("x", "x"), ("",)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                RandomForest(fields)
        ctx = sample()
        duplicate = TrainingContext(ctx.cutoff, RETURN, FeatureBatch(ctx.features.rows * 2), ctx.labels)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            RandomForest(("x",)).fit(duplicate)


if __name__ == "__main__":
    unittest.main()
