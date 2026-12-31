"""Hand-derived reference indicator fixtures; no network or external packages."""

from datetime import datetime, timedelta, timezone
import unittest

from finthesis.components.features import EMA, MACD, RSI, SMA, LaggedReturn, VolumeSMA
from finthesis.core.contracts import Feature, Observation, ObservationContext

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def rows(prices=(10, 12, 14, 13, 15, 17), asset="TEST"):
    return tuple(Observation(asset, START + i * DAY, START + i * DAY,
                             {"close": price, "volume": i * 10})
                 for i, price in enumerate(prices))


def context(observations, cutoff=None):
    return ObservationContext(cutoff or max(row.available_at for row in observations), observations)


class TechnicalFeaturesTest(unittest.TestCase):
    def assert_vector(self, feature, field, expected, observations=None):
        actual = feature.transform(context(observations or rows())).rows
        self.assertEqual(len(actual), len(expected))
        for row, value in zip(actual, expected):
            self.assertAlmostEqual(row.values[field], value, places=10)
        return actual

    def test_lag_simple_returns(self):
        actual = self.assert_vector(LaggedReturn(2), "lagged_return",
                                    [0.4, 1/12, 1/14, 4/13])
        self.assertEqual(actual[0].observed_at, START + 2 * DAY)

    def test_sma_window(self):
        actual = self.assert_vector(SMA(3), "sma", [12, 13, 14, 15])
        self.assertEqual(actual[0].observed_at, START + 2 * DAY)

    def test_ema_sma_seed(self):
        self.assert_vector(EMA(3), "ema", [12, 12.5, 13.75, 15.375])
        self.assert_vector(EMA(1), "ema", [10, 12, 14, 13, 15, 17])

    def test_macd_signal_and_histogram(self):
        # Fast EMA(2): 11, 13, 13, 43/3, 145/9
        # Slow EMA(3): 12, 12.5, 13.75, 15.375
        macd = [0.5, 43/3 - 13.75, 145/9 - 15.375]
        signal = [0.75, (2/3)*macd[1] + 0.25,
                  (2/3)*macd[2] + ((2/3)*macd[1] + 0.25)/3]
        feature = MACD(2, 3, 2)
        actual = self.assert_vector(feature, "macd", macd)
        self.assert_vector(feature, "macd_signal", signal)
        self.assert_vector(feature, "macd_histogram", [a-b for a, b in zip(macd, signal)])
        self.assertEqual(actual[0].observed_at, START + 3 * DAY)

    def test_rsi_wilder_and_degenerate_cases(self):
        # First 3 changes: +2,+2,-1 => average gain 4/3, loss 1/3.
        # Next +2: gain 14/9, loss 2/9; last +2: gain 46/27, loss 4/27.
        self.assert_vector(RSI(3), "rsi", [80, 87.5, 92])
        self.assert_vector(RSI(2), "rsi", [50, 50], rows([5,5,5,5]))
        self.assert_vector(RSI(2), "rsi", [100, 100], rows([1,2,3,4]))
        self.assert_vector(RSI(2), "rsi", [0, 0], rows([4,3,2,1]))

    def test_volume(self):
        self.assert_vector(VolumeSMA(3), "volume_sma", [10,20,30,40])
        self.assert_vector(VolumeSMA(3), "volume", [20,30,40,50])

    def test_manifest_and_configuration(self):
        features = (LaggedReturn(2), SMA(3), EMA(3), MACD(2,3,2), RSI(3), VolumeSMA(3))
        self.assertEqual(len({feature.manifest.id for feature in features}), 6)
        for feature in features:
            with self.subTest(feature=feature):
                self.assertIsInstance(feature, Feature)
                metadata = feature.metadata
                self.assertEqual(metadata.manifest.family, "feature")
                self.assertEqual(set(metadata.output_fields),
                                 set(feature.transform(context(rows())).rows[0].values))
                self.assertFalse(metadata.manifest.network_required)
                self.assertTrue(metadata.parameters)

    def test_warmup_empty_and_invalid_params(self):
        for feature in (LaggedReturn(6), SMA(7), EMA(7), MACD(2,6,2), RSI(6), VolumeSMA(7)):
            self.assertEqual(feature.transform(context(rows())).rows, ())
            self.assertEqual(feature.transform(ObservationContext(START, ())).rows, ())
        for constructor in (LaggedReturn, SMA, EMA, RSI, VolumeSMA):
            for invalid in (0, -1, 2.5, True):
                with self.assertRaises(ValueError):
                    constructor(invalid)
        with self.assertRaises(ValueError):
            MACD(5, 3, 2)

    def test_multiasset_independent_ordering_and_duplicate_rejection(self):
        a, b = rows(asset="A"), rows([100,200,300,400,500,600], asset="B")
        for feature in (LaggedReturn(2), SMA(3), EMA(3), MACD(2,3,2), RSI(3), VolumeSMA(3)):
            expected = feature.transform(context(a)).rows + feature.transform(context(b)).rows
            actual = feature.transform(context(tuple(reversed(a + b)))).rows
            self.assertEqual(actual, expected)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                feature.transform(context(a + a[:1]))

    def test_invalid_input_rejected(self):
        for feature, field, invalid_values in (
            (SMA(1), "close", (float("nan"), float("inf"), 0, -1, True)),
            (VolumeSMA(1), "volume", (float("nan"), float("inf"), -1, True)),
        ):
            for value in invalid_values:
                with self.subTest(feature=feature, value=value), self.assertRaises(ValueError):
                    feature.transform(context((Observation("A", START, START, {field:value}),)))
            with self.assertRaisesRegex(ValueError, "Missing"):
                feature.transform(context((Observation("A", START, START, {}),)))

    def test_future_injection_rejected_and_prefix_invariant(self):
        original = rows()
        injected = Observation("TEST", START+6*DAY, START+6*DAY, {"close":1e8, "volume":1e8})
        for feature in (LaggedReturn(2), SMA(3), EMA(3), MACD(2,3,2), RSI(3), VolumeSMA(3)):
            before = feature.transform(context(original)).rows
            with self.assertRaisesRegex(ValueError, "not available"):
                feature.transform(context(original+(injected,), original[-1].available_at))
            after = feature.transform(context(original+(injected,))).rows
            self.assertEqual(before, after[:len(before)])

    def test_lag_intermediate_availability_propagates(self):
        original = list(rows())
        late = START+8*DAY
        original[1] = Observation("TEST", START+DAY, late, original[1].values)
        result = LaggedReturn(2).transform(context(tuple(original))).rows
        self.assertEqual(result[0].available_at, late)
        self.assertEqual(result[1].available_at, late)
        self.assertEqual(result[2].available_at, result[2].observed_at)

    def test_delayed_observation_availability_propagates(self):
        original = list(rows())
        late = START+8*DAY
        original[0] = Observation("TEST", START, late, original[0].values)
        for feature in (EMA(3), MACD(2,3,2), RSI(3)):
            result = feature.transform(context(tuple(original))).rows
            self.assertTrue(all(row.available_at == late for row in result))
        for feature in (SMA(3), VolumeSMA(3), LaggedReturn(2)):
            result = feature.transform(context(tuple(original))).rows
            self.assertEqual(result[0].available_at, late)
            self.assertEqual(result[1].available_at, result[1].observed_at)


if __name__ == "__main__":
    unittest.main()
