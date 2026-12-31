"""Deterministic ResearchSpec conformance with stdlib-only fixtures."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import unittest

from finthesis.core.research_spec import (
    BacktestPlan, BenchmarkPlan, Budget, ComponentRef, DataPlan, EvaluatePlan,
    HypothesisPlan, InferPlan, ResearchSpec, TaskPlan, TimeRange, TrainPlan,
)

START = datetime(2024, 1, 1, tzinfo=timezone.utc)
END = datetime(2024, 2, 1, tzinfo=timezone.utc)
VERSION = "0.1.0"
BUDGET = Budget(60, 1, 0, False)


def ref(kind, name, parameters=None):
    return ComponentRef(kind, name, VERSION, parameters or {})


DATA = DataPlan(
    ref("dataset", "local/synthetic-bars"),
    TimeRange(START, END),
    ("BTC-USD",),
    (ref("feature", "technical/sma", {"window": 20}),),
)
TASK = TaskPlan(ref("task", "finthesis/log-return"), 1, "utc_day", "close")
MODEL = ref("model", "finthesis/persistence")
MEAN = ref("model", "finthesis/historical-mean")
ERRORS = ref("evaluator", "reference/return-errors")
PORTFOLIO = ref("evaluator", "reference/portfolio-scores", {"period": "UTC day", "currency": "USD"})
STRATEGY = ref("strategy", "reference/buy-and-hold", {"asset": "BTC-USD"})


def spec(plan, *, budget=BUDGET, metadata=None):
    return ResearchSpec(END, "UTC", "utc_daily", 42, budget, plan, metadata=metadata or {})


def benchmark():
    first = spec(InferPlan(DATA, TASK, MODEL, "offline"))
    second = spec(InferPlan(DATA, TASK, MEAN, "offline", "checkpoint-sha256"))
    return BenchmarkPlan((first, second), first.fingerprint())


class ResearchSpecTests(unittest.TestCase):
    def test_roundtrip_all_workflows(self):
        plans = (
            BacktestPlan(DATA, STRATEGY, (PORTFOLIO,), 10000, "USD", 10, 5),
            TrainPlan(DATA, TASK, MEAN),
            InferPlan(DATA, TASK, MODEL, "offline"),
            InferPlan(DATA, TASK, MEAN, "live", "checkpoint-id"),
            EvaluatePlan((ERRORS,), "forecast", "predictions-id", "labels-id", TASK),
            EvaluatePlan((PORTFOLIO,), "portfolio", equity="equity-id"),
            benchmark(),
            HypothesisPlan("Mean reduces MAE", benchmark(), benchmark().experiments[1].fingerprint(),
                           "mae", "lower", .01),
        )
        for plan in plans:
            with self.subTest(plan=plan.kind):
                budget = Budget(120, 1, 0, False) if plan.kind in ("benchmark", "hypothesis") else BUDGET
                original = spec(plan, budget=budget)
                parsed = ResearchSpec.from_json(original.canonical_json())
                self.assertEqual(parsed, original)
                self.assertEqual(parsed.fingerprint(), original.fingerprint())
                self.assertEqual(parsed.to_dict(), original.to_dict())
                self.assertEqual(parsed.kind, plan.kind)

    def test_stable_fingerprint_and_metadata_exclusion(self):
        original = spec(InferPlan(DATA, TASK, MODEL, "offline"), metadata={"note": "first"})
        alternate = replace(original, metadata={"created_at": "later"})
        self.assertEqual(original.fingerprint(), alternate.fingerprint())
        self.assertNotEqual(original.canonical_json(), alternate.canonical_json())
        self.assertEqual(original.fingerprint(), "fa7ee066433545a876a5c3e1ad99e0a157adfe49ea416f4945c67941da8cb2d6")
        self.assertNotEqual(original.fingerprint(), replace(original, seed=43).fingerprint())
        self.assertNotEqual(original.fingerprint(), replace(original, budget=Budget(61, 1, 0, False)).fingerprint())
        offset = original.as_of.astimezone(timezone(timedelta(hours=-8)))
        self.assertEqual(replace(original, as_of=offset).fingerprint(), original.fingerprint())

    def test_typed_numeric_spelling_is_canonical(self):
        plan = BacktestPlan(DATA, STRATEGY, (PORTFOLIO,), 10000, "USD", 10, 0)
        first = spec(plan)
        second = spec(replace(plan, initial_cash=10000.0, fee_bps=10.0, slippage_bps=-0.0))
        self.assertEqual(first, second)
        self.assertEqual(first.fingerprint(), second.fingerprint())
        with self.assertRaises(ValueError):
            BenchmarkPlan((first, second), first.fingerprint())
        b = benchmark()
        candidate = b.experiments[1].fingerprint()
        hypothesis = HypothesisPlan("Mean reduces MAE", b, candidate, "mae", "lower", 0)
        budget = Budget(120, 1, 0, False)
        self.assertEqual(spec(hypothesis, budget=budget).fingerprint(),
                         spec(replace(hypothesis, minimum_improvement=-0.0), budget=budget).fingerprint())
        # Component parameter types remain exact until descriptor-aware validation.
        a = spec(InferPlan(DATA, TASK, ref("model", "test/model", {"x": 1}), "offline"))
        b = spec(InferPlan(DATA, TASK, ref("model", "test/model", {"x": 1.0}), "offline"))
        self.assertNotEqual(a.fingerprint(), b.fingerprint())

    def test_parameter_order_and_copy(self):
        params = {"z": [1, {"c": True}], "a": "abc"}
        first = ref("model", "custom/tree", params)
        second = ref("model", "custom/tree", {"a": "abc", "z": [1, {"c": True}]})
        a = spec(InferPlan(DATA, TASK, first, "offline"))
        b = spec(InferPlan(DATA, TASK, second, "offline"))
        self.assertEqual(a.fingerprint(), b.fingerprint())
        params["z"][1]["c"] = False
        self.assertEqual(a.fingerprint(), b.fingerprint())
        with self.assertRaises(TypeError):
            first.parameters["z"][1]["c"] = False
        mutable = a.to_dict()
        mutable["plan"]["model"]["parameters"]["z"][1]["c"] = False
        self.assertEqual(a.fingerprint(), b.fingerprint())

    def test_nested_metadata_exclusion(self):
        b = benchmark()
        changed = replace(b.experiments[0], metadata={"note": "different"})
        updated = replace(b, experiments=(changed, b.experiments[1]))
        budget = Budget(120, 1, 0, False)
        self.assertEqual(spec(b, budget=budget).fingerprint(), spec(updated, budget=budget).fingerprint())

    def test_invalid_cross_workflow_fields_and_unknown_keys(self):
        original = spec(InferPlan(DATA, TASK, MODEL, "offline")).to_dict()
        for mutate in (
            lambda raw: raw.update(kind="backtest"),
            lambda raw: raw.update(kind="unknown"),
            lambda raw: raw.update(schema_version=2),
            lambda raw: raw.update(schema_version=True),
            lambda raw: raw.pop("schema_version"),
            lambda raw: raw.update(unrecognized=True),
            lambda raw: raw["plan"].update(strategy=STRATEGY),
            lambda raw: raw["plan"].pop("mode"),
            lambda raw: raw["plan"]["data"].update(typo=1),
            lambda raw: raw["plan"]["model"].update(kind="feature"),
            lambda raw: raw["plan"]["task"].update(horizon=0),
            lambda raw: raw["plan"]["task"].update(horizon_unit="session"),
            lambda raw: raw["plan"]["task"].pop("price_field"),
        ):
            raw = json.loads(json.dumps(original))
            mutate(raw)
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                ResearchSpec.from_dict(raw)
        with self.assertRaises(ValueError):
            EvaluatePlan((ERRORS,), "forecast", "p", "l", TASK, equity="invalid")
        with self.assertRaises(ValueError):
            EvaluatePlan((PORTFOLIO,), "portfolio", predictions="p", equity="eq")
        with self.assertRaises(ValueError):
            EvaluatePlan((ERRORS,), "forecast", "p", "l")
        with self.assertRaises(ValueError):
            BacktestPlan(DATA, STRATEGY, (), 10000, "USD", 10, 5)

    def test_invalid_ranges_timezones_and_costs(self):
        for start, end in ((START, START), (END, START), (START.replace(tzinfo=None), END)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                TimeRange(start, end)
        original = spec(InferPlan(DATA, TASK, MODEL, "offline"))
        with self.assertRaisesRegex(ValueError, "beyond as_of"):
            replace(original, as_of=END - timedelta(days=1))
        with self.assertRaisesRegex(ValueError, "IANA"):
            replace(original, timezone="Invalid/Timezone")
        with self.assertRaises(ValueError):
            replace(original, calendar="")
        with self.assertRaises(ValueError):
            replace(original, seed=True)
        with self.assertRaises(ValueError):
            replace(original, seed=2**32)
        for args in ((0,1,0,False), (60,0,0,False), (60,1,-1,False), (60,1,0,1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Budget(*args)
        for cash, fee, slip in ((0,0,0), (100,-1,0), (100,0,float("nan"))):
            with self.assertRaises(ValueError):
                BacktestPlan(DATA, STRATEGY, (PORTFOLIO,), cash, "USD", fee, slip)

    def test_explicit_equity_session_horizon(self):
        t = replace(TASK, horizon=2, horizon_unit="session")
        p = InferPlan(DATA, t, MODEL, "offline")
        s = ResearchSpec(END, "America/New_York", "xnys", 1, BUDGET, p)
        self.assertEqual(ResearchSpec.from_json(s.canonical_json()), s)
        with self.assertRaises(ValueError):
            replace(s, calendar="utc_daily")

    def test_benchmark_baseline_and_parent_budgets(self):
        b = benchmark()
        with self.assertRaises(ValueError):
            HypothesisPlan("invalid", b, b.baseline, "mae", "lower", 0.01)
        with self.assertRaises(ValueError):
            BenchmarkPlan(b.experiments, "not-a-child")
        with self.assertRaises(ValueError):
            BenchmarkPlan((b.experiments[0], b.experiments[0]), b.baseline)
        with self.assertRaises(ValueError):
            BenchmarkPlan((b.experiments[0], spec(TrainPlan(DATA, TASK, MEAN))), b.baseline)
        with self.assertRaisesRegex(ValueError, "Total child time"):
            spec(b)
        with self.assertRaisesRegex(ValueError, "Child network"):
            child = replace(b.experiments[1], budget=Budget(60, 1, 0, True))
            spec(replace(b, experiments=(b.experiments[0], child)), budget=Budget(120,1,0,False))
        with self.assertRaisesRegex(ValueError, "Total child cost"):
            child = replace(b.experiments[1], budget=Budget(60, 1, 10, False))
            spec(replace(b, experiments=(b.experiments[0], child)), budget=Budget(120,1,9,False))
        with self.assertRaisesRegex(ValueError, "share as_of"):
            child = replace(b.experiments[1], timezone="America/New_York")
            spec(replace(b, experiments=(b.experiments[0], child)), budget=Budget(120,1,0,False))

    def test_nonfinite_and_unserializable_json_rejected(self):
        for params in ({"bad": float("nan")}, {"bad": float("inf")}, {"bad": object()}, {1: "bad"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                ref("model", "test/model", params)
        with self.assertRaises(ValueError):
            ComponentRef("model", "invalid", VERSION)
        for version in ("latest", "1.0.0-01", "1.0.1١", "01.0.0"):
            with self.assertRaises(ValueError):
                ComponentRef("model", "test/model", version)
        for version in ("1.2.3-rc.1", "1.2.3+001", "1.2.3-0"):
            self.assertEqual(ComponentRef("model", "test/model", version).version, version)
        with self.assertRaises(ValueError):
            ResearchSpec.from_json('{"kind":"infer","kind":"train"}')
        with self.assertRaises(ValueError):
            ResearchSpec.from_json('{"kind":"infer","as_of":NaN}')

    def test_duplicate_component_refs_and_assets(self):
        with self.assertRaises(ValueError):
            replace(DATA, features=DATA.features * 2)
        with self.assertRaises(ValueError):
            replace(DATA, assets=DATA.assets * 2)


if __name__ == "__main__":
    unittest.main()
