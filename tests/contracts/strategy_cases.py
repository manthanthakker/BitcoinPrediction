"""Golden and point-in-time fixtures for reference strategy components."""

from datetime import datetime, timedelta, timezone
import unittest

from finthesis.components.features import SMA
from finthesis.components.strategies import BuyAndHold, Cash, SMALongCash
from finthesis.core.contracts import (
    DecisionContext, FeatureBatch, Observation, ObservationContext, Signal, Strategy,
)

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def observation(i, values, asset="TEST", availability=None):
    at = START + i * DAY
    return Observation(asset, at, availability or at, values)


def context(i, *rows):
    return DecisionContext(START + i * DAY, FeatureBatch(rows))


class StrategyTests(unittest.TestCase):
    def test_reference_signals_and_metadata(self):
        ctx = context(0, observation(0, {"close": 12}))
        for strategy, expected in ((Cash("TEST"), 0.0), (BuyAndHold("TEST"), 1.0)):
            self.assertIsInstance(strategy, Strategy)
            self.assertEqual(strategy.signal(ctx), (Signal("TEST", START, expected),))
            self.assertEqual(strategy.metadata.manifest.family, "strategy")
            self.assertFalse(strategy.manifest.network_required)
            self.assertEqual(strategy.metadata.input_fields, ())
        self.assertEqual(SMALongCash("TEST").metadata.input_fields, ("close", "sma"))

    def test_sma_golden_crossovers_using_real_feature(self):
        prices = [10, 12, 10, 14, 14, 12]
        expected = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
        strategy = SMALongCash("TEST", window=2)
        for i in range(len(prices)):
            with self.subTest(i=i):
                raw = tuple(observation(j, {"close": price}) for j, price in enumerate(prices[:i+1]))
                indicators = SMA(2).transform(ObservationContext(START+i*DAY, raw)).rows
                signal = strategy.signal(context(i, *raw, *indicators))
                self.assertEqual(signal, (Signal("TEST", START+i*DAY, expected[i]),))

    def test_threshold_equality_and_combined_fields(self):
        strategy = SMALongCash("TEST", threshold=0.1)
        for close, expected in ((109,0), (110,0), (111,1)):
            ctx = context(0, observation(0, {"close":close, "sma":100}))
            self.assertEqual(strategy.signal(ctx)[0].target_weight, expected)

    def test_input_order_independent_and_other_assets_ignored(self):
        rows = (observation(0, {"close":12}), observation(0, {"sma":10}),
                observation(1, {"sma":999}, asset="OTHER"))
        strategy = SMALongCash("TEST")
        self.assertEqual(strategy.signal(context(1,*rows)), strategy.signal(context(1,*reversed(rows))))
        self.assertEqual(strategy.signal(context(1,*rows))[0].target_weight, 1.0)

    def test_missing_and_unknown_assets(self):
        for strategy in (Cash("TEST"), BuyAndHold("TEST"), SMALongCash("TEST")):
            for evidence in ((), (observation(0, {}, asset="OTHER"),)):
                with self.assertRaisesRegex(ValueError, "No observations"):
                    strategy.signal(context(0,*evidence))
        strategy = SMALongCash("TEST")
        with self.assertRaisesRegex(ValueError, "Missing close"):
            strategy.signal(context(0, observation(0, {"sma":10})))
        with self.assertRaisesRegex(ValueError, "Missing SMA"):
            strategy.signal(context(1, observation(0, {"close":10, "sma":10}),
                                    observation(1, {"close":12})))

    def test_missing_plugin_is_not_warmup(self):
        strategy = SMALongCash("TEST", window=2)
        first = observation(0, {"close":10})
        second = observation(1, {"close":11})
        self.assertEqual(strategy.signal(context(0,first))[0].target_weight, 0.0)
        with self.assertRaisesRegex(ValueError, "Missing SMA"):
            strategy.signal(context(1,first,second))
        self.assertEqual(dict(strategy.metadata.parameters)["window"],2)

    def test_duplicate_and_invalid_values(self):
        strategy = SMALongCash("TEST")
        with self.assertRaisesRegex(ValueError, "Duplicate close"):
            strategy.signal(context(0, observation(0, {"close":10}), observation(0, {"close":11})))
        for field in ("close", "sma"):
            for invalid in (0, -1, float("nan"), float("inf"), True):
                values = {"close":10, "sma":9, field:invalid}
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    strategy.signal(context(0, observation(0, values)))

    def test_parameters(self):
        for constructor in (Cash, BuyAndHold, SMALongCash):
            for asset in ("", " ", None):
                with self.assertRaises(ValueError):
                    constructor(asset)
        for window in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                SMALongCash("TEST", window=window)
        for threshold in (-1, float("nan"), float("inf"), True, "0"):
            with self.assertRaises(ValueError):
                SMALongCash("TEST", threshold=threshold)

    def test_future_injection_rejected_and_delayed_close_unavailable(self):
        current = observation(0, {"close":12, "sma":10})
        future = observation(1, {"close":1, "sma":100})
        delayed = observation(0, {"sma":999}, availability=START+DAY)
        strategy = SMALongCash("TEST")
        before = strategy.signal(context(0,current))
        self.assertEqual(before[0].target_weight, 1.0)
        for injected in (future, delayed):
            with self.assertRaisesRegex(ValueError, "not available"):
                strategy.signal(context(0,current,injected))
        self.assertEqual(strategy.signal(context(1,current,future))[0].target_weight, 0.0)
        self.assertEqual(strategy.signal(context(0,current)), before)


if __name__ == "__main__":
    unittest.main()
