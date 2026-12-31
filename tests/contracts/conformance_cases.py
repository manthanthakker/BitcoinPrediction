"""Explicitly trusted built-in fixture dispatch and contributor example.

Run with --catalog to print tested catalog status plus evidence. Passing a tiny
fixture is not certification of every mode (e.g. optional Parquet, live data).
"""

import csv
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from finthesis.components.datasets.legacy_btc import LegacyBTCBars, MANIFEST as LEGACY
from finthesis.components.datasets.local import FileBars, MANIFEST as FILE_BARS, SyntheticBars
from finthesis.components.evaluators import DirectionScores, PortfolioScores, ReturnErrors, QuantileScores
from finthesis.components.features import EMA, MACD, RSI, SMA, LaggedReturn, VolumeSMA
from finthesis.components.models.baselines import HistoricalMean, Persistence
from finthesis.components.models.random_forest import RandomForest
from finthesis.components.strategies import BuyAndHold, Cash, SMALongCash
from finthesis.components.tasks.direction import DirectionUpTask, MANIFEST as DIRECTION
from finthesis.components.tasks.returns import LogReturnTask, QUANTILE_MANIFEST, QuantileLogReturnTask, MANIFEST as RETURN
from finthesis.core.catalog import CatalogCheck, builtin_registry, catalog_health
from finthesis.core.contracts import (
    ComponentManifest, DataRequest, DecisionContext, EquityPoint, EvaluationContext,
    FeatureBatch, InferenceContext, Observation, ObservationContext, Prediction,
    PredictionBatch, TaskRequest, TrainingContext,
)
from finthesis.core.registry import Compatibility, ComponentDescriptor
from finthesis.core.research_spec import (
    Budget, ComponentRef, DataPlan, InferPlan, ResearchSpec, TaskPlan, TimeRange,
)
from finthesis.core.validation import validate
from tests.contracts.conformance import (
    dataset_contract, evaluator_contract, feature_contract, model_contract,
    strategy_contract, task_contract,
)

UTC = timezone.utc
DAY = timedelta(days=1)
START = datetime(2024, 1, 2, tzinfo=UTC)
ASSET = "BTC-USD"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
VERSION = "0.1.0"


def request(days=10):
    return DataRequest((ASSET,), START, START + days * DAY, START + (days - 1) * DAY, "utc_daily")


def rows():
    return SyntheticBars().snapshot(request()).observations


def contexts():
    data = rows()
    return ObservationContext(data[-1].available_at, data), ObservationContext(data[5].available_at, data[:6])


def run_dataset(descriptor):
    if descriptor.manifest.id == "finthesis/synthetic-bars":
        dataset_contract(descriptor, SyntheticBars(), request())
    elif descriptor.manifest.id == "finthesis/legacy-btc-cache":
        provider = LegacyBTCBars(FIXTURES / "synthetic_crypto_daily.csv",
                                 source_revision="fixture-v1", license="MIT", volume_unit="synthetic units")
        dataset_contract(descriptor, provider, request(), LEGACY)
    else:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            records = [{"asset": row.asset, "observed_at": row.observed_at.isoformat(),
                        "available_at": row.available_at.isoformat(), **row.values} for row in rows()]
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            provider = FileBars(path, source_revision="fixture-v1", license="MIT",
                                volume_unit="synthetic units", price_unit="USD/BTC")
            dataset_contract(descriptor, provider, request(), FILE_BARS)


def run_feature(descriptor, component):
    full, prefix = contexts()
    feature_contract(descriptor, component, full, prefix)


def run_task(descriptor, component, manifest):
    data = rows()
    req = TaskRequest(manifest.id, 1, "utc_day", "utc_daily")
    task_contract(descriptor, component, manifest, req, data, data[-1].available_at)


def run_model(descriptor, component):
    data = rows()
    for task, manifest in ((LogReturnTask(), RETURN), (DirectionUpTask(), DIRECTION)):
        req = TaskRequest(manifest.id, 1, "utc_day", "utc_daily")
        defined = task.define(req)
        labels = task.labels(req, data, data[-1].available_at)
        # Exact training rows from this synthetic fixture, already as-of safe.
        train = TrainingContext(data[-1].available_at, defined, FeatureBatch(data), labels)
        infer = InferenceContext(data[-1].available_at, defined, FeatureBatch(data),
                                 {ASSET: data[-1].observed_at + DAY})
        model_contract(descriptor, component, infer, train if "trainable" in descriptor.manifest.capabilities else None)


def run_strategy(descriptor, component):
    full, _ = contexts()
    sma = SMA(2).transform(full).rows
    context = DecisionContext(full.as_of, FeatureBatch(full.observations + sma))
    strategy_contract(descriptor, component, context)


def run_evaluator(descriptor, component):
    data = rows()
    if isinstance(component, PortfolioScores):
        equity = tuple(EquityPoint(START + i * DAY, value, 0, 0)
                       for i, value in enumerate((100, 110, 99)))
        context = EvaluationContext(data[-1].available_at, equity=equity)
    elif isinstance(component, QuantileScores):
        labels=QuantileLogReturnTask().labels(TaskRequest(QUANTILE_MANIFEST.id,1,"utc_day","utc_daily"),
                                               data,data[-1].available_at)
        predictions=PredictionBatch(tuple(Prediction(label.asset,label.origin_at,label.target_end,
                            quantiles=dict(zip(component.quantile_levels,(-.1,0.,.1)))) for label in labels))
        context=EvaluationContext(data[-1].available_at,predictions,labels)
    else:
        task = DirectionUpTask() if isinstance(component, DirectionScores) else LogReturnTask()
        target = DIRECTION if isinstance(component, DirectionScores) else RETURN
        labels = task.labels(TaskRequest(target.id, 1, "utc_day", "utc_daily"), data, data[-1].available_at)
        predictions = PredictionBatch(tuple(Prediction(label.asset, label.origin_at, label.target_end,
                                                        value=0.5 if target == DIRECTION else 0.0)
                                             for label in labels))
        context = EvaluationContext(data[-1].available_at, predictions, labels)
    evaluator_contract(descriptor, component, context)


# The class/factory choices are explicit, never imported from descriptor metadata.
CHECKS = {
    "finthesis/synthetic-bars": run_dataset,
    "finthesis/local-bars": run_dataset,
    "finthesis/legacy-btc-cache": run_dataset,
    "technical/lagged-return": lambda d: run_feature(d, LaggedReturn(2)),
    "technical/sma": lambda d: run_feature(d, SMA(3)),
    "technical/ema": lambda d: run_feature(d, EMA(3)),
    "technical/macd": lambda d: run_feature(d, MACD(2, 3, 2)),
    "technical/rsi": lambda d: run_feature(d, RSI(3)),
    "technical/volume-sma": lambda d: run_feature(d, VolumeSMA(3)),
    "finthesis/log-return": lambda d: run_task(d, LogReturnTask(), RETURN),
    "finthesis/log-return-quantiles": lambda d: run_task(d, QuantileLogReturnTask(), QUANTILE_MANIFEST),
    "finthesis/direction-up": lambda d: run_task(d, DirectionUpTask(), DIRECTION),
    "finthesis/persistence": lambda d: run_model(d, Persistence()),
    "finthesis/historical-mean": lambda d: run_model(d, HistoricalMean()),
    "finthesis/random-forest": lambda d: run_model(d, RandomForest(("close",))),
    "reference/cash": lambda d: run_strategy(d, Cash(ASSET)),
    "reference/buy-and-hold": lambda d: run_strategy(d, BuyAndHold(ASSET)),
    "reference/sma-long-cash": lambda d: run_strategy(d, SMALongCash(ASSET, window=2)),
    "reference/return-errors": lambda d: run_evaluator(d, ReturnErrors()),
    "reference/direction-scores": lambda d: run_evaluator(d, DirectionScores()),
    "reference/quantile-scores": lambda d: run_evaluator(d, QuantileScores((.1,.5,.9),(.1,.9))),
    "reference/portfolio-scores": lambda d: run_evaluator(d, PortfolioScores("UTC day", "USD")),
}


def tested_catalog():
    registry = builtin_registry()
    results = []
    for identifier, check in sorted(CHECKS.items()):
        descriptor = registry.lookup(identifier)
        evidence = f"tests.contracts.conformance_cases:{identifier} tiny offline fixture"
        try:
            check(descriptor)
        except Exception as error:
            results.append(CatalogCheck(identifier, descriptor.manifest.version, "failed",
                                        f"{evidence}; {type(error).__name__}: {error}"))
        else:
            results.append(CatalogCheck(identifier, descriptor.manifest.version, "passed", evidence))
    return catalog_health(registry, results)


class CloseTimesTwo:
    """Example contributor feature: independently transform one field."""

    manifest = ComponentManifest("contributor/close-times-two", "feature", VERSION,
                                 "Twice the close", "MIT", ("point-in-time", "multi-asset"))

    def transform(self, context):
        return FeatureBatch(tuple(Observation(row.asset, row.observed_at, row.available_at,
                                              {"double_close": 2 * row.values["close"]})
                                  for row in context.observations))


class UniversalConformanceTests(unittest.TestCase):
    def test_all_builtins_explicitly_checked(self):
        report = tested_catalog()
        # Heavy optional adapters are explicitly untested here; separate
        # mocked contract tests do not certify actual model execution.
        optional = {"finthesis/chronos2-zero-shot", "finthesis/chronos2-lora", "finthesis/chronos-bolt-tiny"}
        self.assertEqual(set(CHECKS) | optional, {entry["id"] for entry in report})
        for entry in report:
            with self.subTest(entry=entry["id"]):
                expected = "untested" if entry["id"] in optional else "passed"
                self.assertEqual(entry["conformance"]["status"], expected, entry["conformance"]["evidence"])

    def test_optional_bolt_is_not_certified_by_mock_backend(self):
        report = {entry["id"]: entry["conformance"]["status"] for entry in tested_catalog()}
        self.assertEqual(report["finthesis/chronos-bolt-tiny"], "untested")

    def test_custom_feature_has_no_engine_ui_changes(self):
        registry = builtin_registry()
        component = CloseTimesTwo()
        descriptor = ComponentDescriptor(
            component.manifest, f"{type(component).__module__}:{type(component).__name__}",
            compatibility=Compatibility(required_fields=("close",), provided_fields=("double_close",)),
        )
        registry.register(descriptor)
        full, prefix = contexts()
        feature_contract(descriptor, component, full, prefix)
        self.assertEqual(component.transform(full).rows[0].values["double_close"], 200)
        def ref(kind, name, params=None):
            return ComponentRef(kind, name, VERSION, params or {})
        data = DataPlan(ref("dataset", "finthesis/synthetic-bars"),
                        TimeRange(START, START + 10 * DAY), (ASSET,),
                        (ref("feature", component.manifest.id),))
        task = TaskPlan(ref("task", RETURN.id), 1, "utc_day", "close")
        plan = InferPlan(data, task, ref("model", "finthesis/random-forest",
                                        {"feature_fields": ["double_close"]}), "offline", "checkpoint-id")
        spec = ResearchSpec(START + 10 * DAY, "UTC", "utc_daily", 42, Budget(60, 1, 0, False), plan)
        validated = validate(spec, registry)
        self.assertTrue(validated.valid, validated.issues)
        self.assertIn(component.manifest.id, [entry["id"] for entry in registry.discover()])
        # Bad manifest divergence and future leakage are caught generically.
        with self.assertRaises(AssertionError):
            feature_contract(replace(descriptor, manifest=replace(component.manifest, version="0.2.0")),
                             component, full, prefix)

        class BadFutureFeature(CloseTimesTwo):
            def transform(self, context):
                return FeatureBatch(tuple(Observation(row.asset, row.observed_at, row.available_at,
                                                       {"double_close": context.observations[-1].values["close"]})
                                          for row in context.observations))

        broken = BadFutureFeature()
        bad_descriptor = replace(descriptor, entry_point=f"{type(broken).__module__}:{type(broken).__name__}")
        with self.assertRaisesRegex(AssertionError, "Future data"):
            feature_contract(bad_descriptor, broken, full, prefix)

    def test_provider_cannot_silently_change_requested_scope(self):
        class WrongScope(SyntheticBars):
            def snapshot(self, original):
                return super().snapshot(replace(original, start=original.start + DAY))
        provider = WrongScope()
        descriptor = builtin_registry().lookup("finthesis/synthetic-bars")
        descriptor = replace(descriptor, entry_point=f"{type(provider).__module__}:{type(provider).__name__}")
        with self.assertRaisesRegex(AssertionError, "scope mismatch"):
            dataset_contract(descriptor, provider, request())

    def test_health_evidence_is_local_exact_and_explicit(self):
        registry = builtin_registry()
        report = catalog_health(registry)
        self.assertTrue(all(entry["conformance"]["status"] == "untested" for entry in report))
        id_ = "technical/sma"
        passed = CatalogCheck(id_, VERSION, "passed", "explicit trusted test")
        failed = CatalogCheck("technical/ema", VERSION, "failed", "fixture failure")
        report = catalog_health(registry, (passed, failed))
        by_id = {entry["id"]: entry["conformance"] for entry in report}
        self.assertEqual(by_id[id_]["status"], "passed")
        self.assertEqual(by_id["technical/ema"]["status"], "failed")
        self.assertEqual(by_id["technical/rsi"]["status"], "untested")
        with self.assertRaises(ValueError):
            catalog_health(registry, (passed, passed))
        with self.assertRaises(LookupError):
            catalog_health(registry, (CatalogCheck(id_, "0.9.0", "passed", "stale"),))
        for bad in (None, "", 1):
            with self.assertRaises(ValueError):
                CatalogCheck(id_, bad, "passed", "invalid version")


if __name__ == "__main__":
    if sys.argv[1:] == ["--catalog"]:
        report = tested_catalog()
        print(json.dumps(report, indent=2, sort_keys=True))
        sys.exit(int(any(entry["conformance"]["status"] == "failed" for entry in report)))
    unittest.main()
