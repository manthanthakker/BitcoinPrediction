"""PIT materialization, split-only fit and safe checkpoint inference fixtures."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import log
import unittest
from unittest.mock import patch

from finthesis.components.datasets.local import SyntheticBars
from finthesis.components.features import SMA
from finthesis.components.models.baselines import HistoricalMean, Persistence
from finthesis.components.models.random_forest import RandomForest
from finthesis.components.tasks.returns import LogReturnTask, MANIFEST
from finthesis.core.contracts import (
    InferenceContext, Prediction, PredictionBatch, TaskDefinition, TaskRequest,
)
from finthesis.core.research_spec import ComponentRef, DataPlan, TaskPlan, TimeRange
from finthesis.engine.inference.predict import predict_origins, validate_predictions
from finthesis.engine.training.checkpoints import HistoricalMeanCodec, fit_checkpoint
from finthesis.engine.training.materialize import (
    BoundForecastData, ForecastOrigin, ForecastPolicy, materialize_origins, resolve_forecast_data, settled_labels,
)
from finthesis.engine.training.splits import FoldWindow, SplitSchedule

START = datetime(2024, 1, 2, tzinfo=timezone.utc)
DAY = timedelta(days=1)
ASSET = "BTC-USD"
TASK = TaskPlan(ComponentRef("task", MANIFEST.id, "0.1.0"), 1, "utc_day", "close")
DATA = DataPlan(ComponentRef("dataset", "finthesis/synthetic-bars", "0.1.0"),
                TimeRange(START, START+50*DAY), (ASSET,),
                (ComponentRef("feature", "technical/sma", "0.1.0", {"window": 3}),))
MEAN = ComponentRef("model", "finthesis/historical-mean", "0.1.0")
PERSIST = ComponentRef("model", "finthesis/persistence", "0.1.0")


def day(i):
    return START+i*DAY


def policy(training=True):
    schedule = SplitSchedule(FoldWindow(day(5), day(20)), FoldWindow(day(20), day(27)),
                             FoldWindow(day(27), day(34)), FoldWindow(day(34), day(42)), day(50))
    origins = tuple(ForecastOrigin(day(i), day(i)) for i in (range(5, 42) if training else (35, 40)))
    return ForecastPolicy(origins, "utc_daily", split=schedule if training else None,
                          standardize_fields=("close",) if training else ())


class SpyProvider:
    def __init__(self):
        self.provider = SyntheticBars()
        self.requests = []

    def snapshot(self, request):
        self.requests.append(request)
        return self.provider.snapshot(request)


def checkpoint_fixture():
    task = LogReturnTask()
    bound = resolve_forecast_data(SyntheticBars(), DATA, TASK, task, day(50), policy())
    vectors = materialize_origins(bound, (SMA(3),))
    labels = settled_labels(bound, task)
    ckpt = fit_checkpoint(bound, vectors, labels, HistoricalMean(), MEAN, HistoricalMeanCodec(),
                          spec_sha256="a"*64, plan_sha256="b"*64, code_sha256="c"*64)
    return bound, vectors, labels, ckpt


class TrainInferTests(unittest.TestCase):
    def test_per_origin_snapshots_labels_phase_cutoffs_and_policy_bound_digest(self):
        provider = SpyProvider()
        bound = resolve_forecast_data(provider, DATA, TASK, LogReturnTask(), day(50), policy())
        self.assertEqual(len(provider.requests), len(bound.origins)+4)
        for item, request in zip(bound.origins, provider.requests):
            self.assertEqual(request.as_of, item.origin.decision_at)
            self.assertEqual(request.end, item.origin.close_at+timedelta(microseconds=1))
            self.assertTrue(all(row.available_at <= request.as_of for row in item.snapshot.observations))
        self.assertEqual([query.as_of for query in provider.requests[-4:]], [day(20), day(27), day(34), day(50)])
        before = len(provider.requests)
        vectors = materialize_origins(bound, (SMA(3),))
        labels = settled_labels(bound, LogReturnTask())
        self.assertEqual(len(provider.requests), before)  # No refetch after binding.
        self.assertTrue(all(not hasattr(context, "labels") for context in vectors))
        self.assertEqual(vectors[0].features.rows[0].values["sma"], 104.0)
        self.assertEqual(vectors[0].target_ends[ASSET], day(6))
        self.assertTrue(all(label.target_end < day(20) for label in labels if label.origin_at < day(20)))
        same = resolve_forecast_data(SyntheticBars(), DATA, TASK, LogReturnTask(), day(50), policy())
        self.assertEqual(bound.fingerprint(), same.fingerprint())
        modified = replace(policy(), standardize_fields=())
        variant = resolve_forecast_data(SyntheticBars(), DATA, TASK, LogReturnTask(), day(50), modified)
        self.assertNotEqual(bound.fingerprint(), variant.fingerprint())
        restored = BoundForecastData.from_payload(bound.to_payload())
        self.assertEqual(bound.fingerprint(), restored.fingerprint())
        self.assertEqual(vectors, materialize_origins(restored, (SMA(3),)))
        self.assertEqual(labels, settled_labels(restored, LogReturnTask()))

    def test_checkpoint_golden_purged_training_and_label_free_inference(self):
        bound, vectors, labels, checkpoint = checkpoint_fixture()
        self.assertEqual(checkpoint.training_count, 14)
        self.assertEqual(checkpoint.fit_cutoff, day(20))
        expected = sum(log((101+i)/(100+i)) for i in range(5, 19))/14
        self.assertAlmostEqual(checkpoint.state["means"][ASSET], expected)
        self.assertEqual(checkpoint.transform_state.fields, ("close",))
        self.assertAlmostEqual(checkpoint.transform_state.means[0], 111.5)
        self.assertEqual(checkpoint.fingerprint(), checkpoint_fixture()[-1].fingerprint())
        provider = SpyProvider()
        task = LogReturnTask()
        inference = resolve_forecast_data(provider, DATA, TASK, task, day(50), policy(False))
        self.assertEqual(len(provider.requests), 2)
        self.assertEqual(inference.label_snapshots, ())
        with self.assertRaisesRegex(ValueError, "no label evidence"):
            settled_labels(inference, task)
        contexts = materialize_origins(inference, (SMA(3),))
        with patch.object(HistoricalMean, "fit", side_effect=AssertionError("hidden fit")):
            forecasts = predict_origins(HistoricalMean(), MEAN, TASK, contexts,
                                        checkpoint=checkpoint, codec=HistoricalMeanCodec(), feature_refs=DATA.features)
        self.assertEqual(len(forecasts.rows), 2)
        self.assertEqual([row.origin_at for row in forecasts.rows], [day(35), day(40)])
        self.assertEqual([row.target_end for row in forecasts.rows], [day(36), day(41)])
        for row in forecasts.rows:
            self.assertAlmostEqual(row.value, expected)
        baseline = predict_origins(Persistence(), PERSIST, TASK, contexts)
        self.assertTrue(all(row.value == 0 for row in baseline.rows))

    def test_held_value_mutation_does_not_change_fitted_state(self):
        bound, vectors, labels, original = checkpoint_fixture()

        class ChangedFuture(SpyProvider):
            def snapshot(self, request):
                snap = super().snapshot(request)
                # Deliberately change post-train data while leaving provider
                # metadata untouched. Actual frozen-content digest still changes.
                rows = tuple(replace(row, values={**row.values, "close": row.values["close"]+100})
                             if row.observed_at >= day(21) else row for row in snap.observations)
                return replace(snap, observations=rows)

        future = resolve_forecast_data(ChangedFuture(), DATA, TASK, LogReturnTask(), day(50), policy())
        changed = fit_checkpoint(future, materialize_origins(future, (SMA(3),)), settled_labels(future, LogReturnTask()),
                                 HistoricalMean(), MEAN, HistoricalMeanCodec(),
                                 spec_sha256="a"*64, plan_sha256="b"*64, code_sha256="c"*64)
        self.assertEqual(original.state, changed.state)
        self.assertEqual(original.training_sha256, changed.training_sha256)
        self.assertEqual(original.transform_state, changed.transform_state)
        self.assertNotEqual(bound.fingerprint(), future.fingerprint())

    def test_missing_or_wrong_checkpoint_and_mismatched_training_origins(self):
        bound, vectors, labels, checkpoint = checkpoint_fixture()
        context = vectors[-1:]
        with self.assertRaisesRegex(ValueError, "explicit checkpoint"):
            predict_origins(HistoricalMean(), MEAN, TASK, context)
        with self.assertRaisesRegex(ValueError, "does not accept"):
            predict_origins(Persistence(), PERSIST, TASK, context, checkpoint=checkpoint, codec=HistoricalMeanCodec(), feature_refs=DATA.features)
        with self.assertRaisesRegex(ValueError, "feature recipe"):
            predict_origins(HistoricalMean(), MEAN, TASK, context, checkpoint=checkpoint,
                            codec=HistoricalMeanCodec(), feature_refs=())
        with self.assertRaisesRegex(ValueError, "cutoff follows"):
            predict_origins(HistoricalMean(), MEAN, TASK, vectors[:1],
                            checkpoint=checkpoint, codec=HistoricalMeanCodec(), feature_refs=DATA.features)
        with self.assertRaisesRegex(ValueError, "checkpoint codec"):
            forest = ComponentRef("model", "finthesis/random-forest", "0.1.0", {"feature_fields": ["close"]})
            fit_checkpoint(bound, vectors, labels, RandomForest(("close",)), forest, HistoricalMeanCodec(),
                           spec_sha256="a"*64, plan_sha256="b"*64, code_sha256="c"*64)
        with self.assertRaisesRegex(ValueError, "cohort differs"):
            fit_checkpoint(bound, vectors[1:], labels, HistoricalMean(), MEAN, HistoricalMeanCodec(),
                           spec_sha256="a"*64, plan_sha256="b"*64, code_sha256="c"*64)
        with self.assertRaises(ValueError):
            replace(checkpoint, state={"means": {ASSET: float("nan")}})
        with self.assertRaises(ValueError):
            HistoricalMeanCodec().decode({"means": {ASSET: "10"}}, checkpoint.definition, checkpoint.fit_cutoff)

    def test_reject_truncated_declared_session_calendar_before_provider_access(self):
        from finthesis.core.research_spec import ComponentRef
        closes = tuple(day(i) for i in (1, 2, 3, 4, 5, 6))
        declared = {"id": "test-sessions", "start": day(0).isoformat(), "end": day(7).isoformat(),
                    "closes": [close.isoformat() for close in closes]}
        data = replace(DATA, dataset=ComponentRef("dataset", "finthesis/local-bars", "0.1.0", {"calendar": declared}),
                       interval=TimeRange(day(1), day(7)))
        task = replace(TASK, horizon_unit="session")
        # Origin history is identical; omission of the next future session
        # would shift target from day(4) to day(5).
        bad = ForecastPolicy((ForecastOrigin(day(3), day(3)),), "test-sessions",
                             session_closes=tuple(close for close in closes if close != day(4)))
        provider = SpyProvider()
        with self.assertRaisesRegex(ValueError, "session roster differs"):
            resolve_forecast_data(provider, data, task, LogReturnTask(), day(7), bad)
        self.assertEqual(provider.requests, [])

    def test_prediction_schema_rejects_incomplete_wrong_target_and_crossing_quantiles(self):
        _, contexts, _, _ = checkpoint_fixture()
        context = contexts[-1]
        asset, end = next(iter(context.target_ends.items()))
        for predictions in (
            PredictionBatch(()),
            PredictionBatch((Prediction(asset, context.origin_at, end+DAY, 1.0),)),
            PredictionBatch((Prediction(asset, context.origin_at, end, float("nan")),)),
            PredictionBatch((Prediction(asset, context.origin_at, end, 1.0, {.5: 1.0}),)),
        ):
            with self.assertRaises(ValueError):
                validate_predictions(context, predictions)
        quantile_task = TaskDefinition(TaskRequest(MANIFEST.id, 1, "utc_day", "utc_daily"), "quantile")
        quantile_context = InferenceContext(context.origin_at, quantile_task, context.features, context.target_ends)
        validate_predictions(quantile_context, PredictionBatch((Prediction(asset, context.origin_at, end,
                                                                           quantiles={.1: 0, .9: 1}),)))
        with self.assertRaisesRegex(ValueError, "Crossing"):
            validate_predictions(quantile_context, PredictionBatch((Prediction(asset, context.origin_at, end,
                                                                               quantiles={.1: 1, .9: 0}),)))


class DurableWorkflowTests(unittest.TestCase):
    def test_reject_alternate_bound_payload_and_forged_task_definition(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from finthesis.core.catalog import builtin_registry
        from finthesis.core.research_spec import Budget, InferPlan, ResearchSpec
        from finthesis.engine.artifacts.store import ArtifactStore
        from finthesis.engine.runtime.planner import compile_plan
        from finthesis.engine.training.handlers import ForecastHandlers, persist_forecast_binding
        from finthesis.engine.training.materialize import plain

        with TemporaryDirectory() as folder:
            store = ArtifactStore(Path(folder))
            handlers = ForecastHandlers(store, code_sha256="c"*64)
            plan = compile_plan(ResearchSpec(day(50), "UTC", "utc_daily", 42, Budget(60,1,0,False),
                                             InferPlan(DATA, TASK, PERSIST, "offline")), builtin_registry())
            leaf = plan.spec.plan
            bound = resolve_forecast_data(SyntheticBars(), leaf.data, leaf.task, LogReturnTask(), day(50), policy(False))
            alternate_policy = replace(policy(False), origins=(ForecastOrigin(day(36), day(36)), ForecastOrigin(day(40), day(40))))
            alternate = resolve_forecast_data(SyntheticBars(), leaf.data, leaf.task, LogReturnTask(),
                                              day(50), alternate_policy)
            key = "dataset:root.bind-data"
            ref = persist_forecast_binding(store, bound, key)
            alt_ref = persist_forecast_binding(store, alternate, key)
            ctx = SimpleNamespace(plan=plan, stage=plan.stages[-1], dataset_binding_digest=ref.digest)
            forged_context = store.put("inference_context", {"binding_digest": alt_ref.digest,
                                                             "contexts": plain(materialize_origins(alternate, (SMA(3),)))})
            with self.assertRaisesRegex(ValueError, "exact resolved dataset"):
                handlers._vectors(store.artifact_value(forged_context), ctx)
            # Even a verified digest and correctly scoped source cannot change
            # the trusted task output definition for the requested task ID.
            forged = replace(bound, definition=replace(bound.definition, output_kind="probability"))
            forged_ref = persist_forecast_binding(store, forged, key)
            ctx.dataset_binding_digest = forged_ref.digest
            with self.assertRaisesRegex(ValueError, "trusted task adapter"):
                handlers._bound(store.artifact_value(forged_ref), ctx)

    def test_executor_train_checkpoint_restore_inference_and_reuse(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from finthesis.core.catalog import builtin_registry
        from finthesis.core.research_spec import Budget, InferPlan, ResearchSpec, TrainPlan
        from finthesis.engine.artifacts.records import CheckpointRecord, PredictionEvidence
        from finthesis.engine.artifacts.store import ArtifactStore
        from finthesis.engine.runtime.executor import LocalExecutor, LocalRunStore
        from finthesis.engine.runtime.planner import compile_plan
        from finthesis.engine.training.handlers import ForecastHandlers, persist_forecast_binding, read_forecast_binding

        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = ArtifactStore(root / "artifacts")
            registry = builtin_registry()
            run_store = LocalRunStore(root / "runtime")
            handlers = ForecastHandlers(store, code_sha256="c"*64)
            executor = LocalExecutor(run_store, registry, handlers.handlers(), code_sha256="c"*64)
            train_spec = ResearchSpec(day(50), "UTC", "utc_daily", 42, Budget(60, 1, 0, False),
                                      TrainPlan(DATA, TASK, MEAN))
            train_plan = compile_plan(train_spec, registry)
            train_leaf = train_plan.spec.plan
            source = SpyProvider()
            bound = resolve_forecast_data(source, train_leaf.data, train_leaf.task,
                                          LogReturnTask(), day(50), policy())
            key = "dataset:root.bind-data"
            ref = persist_forecast_binding(store, bound, key)
            restored = read_forecast_binding(store, ref, key)
            self.assertEqual(restored.fingerprint(), bound.fingerprint())
            calls = len(source.requests)
            resolved = {key: store.artifact_value(ref)}
            result = executor.submit(train_plan, resolved)
            self.assertEqual(result.record.status, "succeeded", result.record)
            manifest = store.publish_run(train_plan, result.record)
            checkpoint_output = result.outputs[("root.fit-model", "result")]
            checkpoint_ref = store.resolve("checkpoint", checkpoint_output.digest)
            record = store.read_record(checkpoint_ref)
            self.assertIsInstance(record, CheckpointRecord)
            self.assertEqual(record.fit_cutoff, day(20))
            self.assertEqual(record.state["training_count"], 14)
            self.assertEqual(record.plan_sha256, train_plan.fingerprint())
            self.assertEqual(manifest.status, "succeeded")
            # Repeat submission uses the same persisted immutable binding, does
            # not re-fetch data or fit again even in a new executor instance.
            with patch.object(HistoricalMean, "fit", side_effect=AssertionError("duplicate fit")):
                reopened = LocalExecutor(run_store, registry, handlers.handlers(), code_sha256="c"*64)
                duplicate = reopened.submit(train_plan, {key: store.artifact_value(ref)})
            self.assertTrue(duplicate.reused)
            self.assertEqual(len(source.requests), calls)

            infer_spec = ResearchSpec(day(50), "UTC", "utc_daily", 42, Budget(60, 1, 0, False),
                                      InferPlan(DATA, TASK, MEAN, "offline", checkpoint_ref.digest))
            infer_plan = compile_plan(infer_spec, registry)
            infer_leaf = infer_plan.spec.plan
            infer_source = SpyProvider()
            infer_bound = resolve_forecast_data(infer_source, infer_leaf.data, infer_leaf.task,
                                                LogReturnTask(), day(50), policy(False))
            self.assertEqual(len(infer_source.requests), 2)
            self.assertFalse(infer_bound.label_snapshots)
            infer_ref = persist_forecast_binding(store, infer_bound, key)
            resolved = {key: store.artifact_value(infer_ref),
                        f"external:checkpoint:{checkpoint_ref.digest}": store.artifact_value(checkpoint_ref)}
            with patch.object(HistoricalMean, "fit", side_effect=AssertionError("hidden inference fit")), \
                 patch.object(LogReturnTask, "labels", side_effect=AssertionError("hidden inference labels")):
                result = executor.submit(infer_plan, resolved)
            self.assertEqual(result.record.status, "succeeded", result.record)
            store.publish_run(infer_plan, result.record)
            predictions = store.read_record(store.resolve("predictions", result.outputs[("root.predict", "result")].digest))
            self.assertIsInstance(predictions, PredictionEvidence)
            self.assertEqual(len(predictions.records), 2)
            self.assertEqual(predictions.checkpoint_digest, checkpoint_ref.digest)
            self.assertEqual(predictions.fit_cutoff, day(20))
            expected = sum(log((101+i)/(100+i)) for i in range(5, 19))/14
            self.assertTrue(all(abs(record.value-expected) < 1e-12 for record in predictions.records))
            self.assertEqual([record.target_end for record in predictions.records], [day(36), day(41)])
            # A truly independent runtime store executes the same plan against
            # persisted inputs again; deterministic artifact identity agrees.
            second = LocalExecutor(LocalRunStore(root / "runtime-repeat"), registry, handlers.handlers(),
                                   code_sha256="c"*64)
            repeated = second.submit(infer_plan, resolved)
            self.assertEqual(repeated.record.status, "succeeded")
            self.assertFalse(repeated.reused)
            self.assertEqual(repeated.outputs[("root.predict", "result")].digest,
                             result.outputs[("root.predict", "result")].digest)
            # Persistence uses identical forecast schema with no checkpoint.
            baseline_spec = replace(infer_spec, plan=replace(infer_plan.spec.plan, model=PERSIST, checkpoint=None))
            baseline_plan = compile_plan(baseline_spec, registry)
            with patch.object(LogReturnTask, "labels", side_effect=AssertionError("hidden labels")):
                baseline = executor.submit(baseline_plan, {key: store.artifact_value(infer_ref)})
            self.assertEqual(baseline.record.status, "succeeded")
            baseline_evidence = store.read_record(store.resolve("predictions", baseline.outputs[("root.predict", "result")].digest))
            self.assertIsInstance(baseline_evidence, PredictionEvidence)
            self.assertIsNone(baseline_evidence.checkpoint_digest)
            self.assertEqual([record.value for record in baseline_evidence.records], [0, 0])
            # A failed origin remains a typed cohort record, never an invented
            # scalar or silently dropped decision.
            class FailingMean(HistoricalMean):
                def predict(self, state, context):
                    if context.origin_at == day(35):
                        raise ValueError("private runtime detail")
                    return super().predict(state, context)

            from finthesis.engine.training.handlers import reference_component
            def resolver(ref):
                return FailingMean() if ref.id == MEAN.id else reference_component(ref)
            failing_handlers = ForecastHandlers(store, code_sha256="d"*64, resolve_component=resolver)
            failing = LocalExecutor(LocalRunStore(root/"runtime-failing"), registry,
                                    failing_handlers.handlers(), code_sha256="d"*64)
            attempted = failing.submit(infer_plan, resolved)
            self.assertEqual(attempted.record.status, "succeeded")
            store.publish_run(infer_plan, attempted.record)
            failed_evidence = store.read_record(store.resolve("predictions", attempted.outputs[("root.predict", "result")].digest))
            self.assertEqual([record.status for record in failed_evidence.records], ["failed", "ok"])
            self.assertIsNone(failed_evidence.records[0].value)
            self.assertNotIn("private runtime detail", failed_evidence.records[0].reason)
            self.assertEqual([record.origin_at for record in failed_evidence.records], [day(35), day(40)])



if __name__ == "__main__":
    unittest.main()
