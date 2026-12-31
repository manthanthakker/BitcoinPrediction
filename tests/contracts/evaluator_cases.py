"""Exact offline reference metrics and strict evidence validation."""

from datetime import datetime, timedelta, timezone
from math import log, sqrt
import unittest

from finthesis.components.evaluators import DirectionScores, PortfolioScores, ReturnErrors
from finthesis.core.contracts import (
    EquityPoint, EvaluationContext, Evaluator, Prediction, PredictionBatch, SettledLabel,
)

START = datetime(2024, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def prediction(i, value, asset="TEST", horizon=1, quantiles=None):
    origin = START + i * DAY
    return Prediction(asset, origin, origin + horizon * DAY, value, quantiles or {})


def label(i, value, asset="TEST", horizon=1):
    origin = START + i * DAY
    end = origin + horizon * DAY
    return SettledLabel(asset, origin, end, end + timedelta(hours=1), value)


def forecasts(p, y):
    return EvaluationContext(START+10*DAY, PredictionBatch(tuple(p)), tuple(y))


def equity(values, turnover=(0, 1, 0.5), costs=(0, 2, 3)):
    return tuple(EquityPoint(START+i*DAY, v, t, c)
                 for i, (v,t,c) in enumerate(zip(values, turnover, costs)))


def portfolio(points):
    return EvaluationContext(START+10*DAY, equity=tuple(points))


class EvaluatorTests(unittest.TestCase):
    def test_return_errors_exact_and_order_independent(self):
        evaluator = ReturnErrors()
        # Absolute errors .01, .03, .02
        predictions = [prediction(0, .01), prediction(1, -.02), prediction(2, 0)]
        labels = [label(0, .02), label(1, .01), label(2, -.02)]
        result = evaluator.evaluate(forecasts(predictions, list(reversed(labels))))
        self.assertAlmostEqual(result.values["mae"], .02)
        self.assertAlmostEqual(result.values["rmse"], sqrt(.0014/3))
        self.assertEqual(result, evaluator.evaluate(forecasts(list(reversed(predictions)), labels)))
        perfect = evaluator.evaluate(forecasts([prediction(0, 1)], [label(0, 1)]))
        self.assertEqual(dict(perfect.values), {"mae":0.0,"rmse":0.0})

    def test_direction_exact_probabilities_threshold_and_ties(self):
        evaluator = DirectionScores()
        pairs = ((.8, 1), (.25, 0), (.5, 0), (.1, 1))
        result = evaluator.evaluate(forecasts(
            [prediction(i,p) for i,(p,_) in enumerate(pairs)],
            [label(i,y) for i,(_,y) in enumerate(pairs)],
        ))
        self.assertAlmostEqual(result.values["direction_accuracy"], .5)
        self.assertAlmostEqual(result.values["brier"], (.04+.0625+.25+.81)/4)
        self.assertAlmostEqual(result.values["log_loss"], -log(.8*.75*.5*.1)/4)
        result = DirectionScores(threshold=.6).evaluate(forecasts(
            [prediction(0,.5)], [label(0,0)]))
        self.assertEqual(result.values["direction_accuracy"],1.0)

    def test_direction_log_loss_clipping(self):
        result = DirectionScores(epsilon=.01).evaluate(forecasts(
            [prediction(0,0), prediction(1,1)], [label(0,1), label(1,0)]))
        self.assertAlmostEqual(result.values["log_loss"], -log(.01))
        self.assertEqual(result.values["brier"],1.0)
        for invalid in (-.1,0,1,True,float("nan")):
            with self.assertRaises(ValueError):
                DirectionScores(threshold=invalid)
        for invalid in (0,0.5,1e-100,True,float("nan")):
            with self.assertRaises(ValueError):
                DirectionScores(epsilon=invalid)

    def test_matching_must_be_exact_and_nonempty(self):
        p, y = prediction(0,.2), label(0,.1)
        mismatches = [
            ([],[]), ([p],[]), ([],[y]), ([p,p],[y]), ([p],[y,y]),
            ([p],[label(0,.1,asset="OTHER")]), ([p],[label(0,.1,horizon=2)]),
            ([p],[label(1,.1)]), ([p],[y,label(1,.1)]),
            ([p,prediction(1,.2)],[y]),
        ]
        for predicted, actual in mismatches:
            with self.subTest(predicted=predicted, actual=actual), self.assertRaises(ValueError):
                ReturnErrors().evaluate(forecasts(predicted,actual))

    def test_scalar_and_finite_required(self):
        for invalid in (None, True, float("nan"), float("inf"), "1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ReturnErrors().evaluate(forecasts([prediction(0,invalid)],[label(0,0)]))
            with self.assertRaises(ValueError):
                ReturnErrors().evaluate(forecasts([prediction(0,0)],[label(0,invalid)]))
        with self.assertRaisesRegex(ValueError, "quantiles"):
            ReturnErrors().evaluate(forecasts([prediction(0,None,quantiles={.5:.2})],[label(0,0)]))
        for p,y in ((1.1,1),(-.1,0),(.5,.4)):
            with self.assertRaises(ValueError):
                DirectionScores().evaluate(forecasts([prediction(0,p)],[label(0,y)]))
        # Large representable errors should not overflow intermediate squaring.
        result = ReturnErrors().evaluate(forecasts(
            [prediction(0,1e200), prediction(1,1e200)], [label(0,0), label(1,0)]))
        self.assertEqual(result.values["rmse"],1e200)
        with self.assertRaises(ValueError):
            ReturnErrors().evaluate(forecasts([prediction(0,1e308)],[label(0,-1e308)]))

    def test_future_and_unsettled_labels_rejected_by_context(self):
        with self.assertRaisesRegex(ValueError, "not settled"):
            EvaluationContext(START+DAY, PredictionBatch((prediction(0,.2),)), (label(0,.1),))
        with self.assertRaisesRegex(ValueError, "not matured"):
            EvaluationContext(START, PredictionBatch((prediction(0,.2),)))

    def test_portfolio_exact_net_equity_no_double_cost(self):
        evaluator = PortfolioScores(period="exchange session", currency="USD")
        result = evaluator.evaluate(portfolio(equity([100,110,99])))
        # Net total return -1%; period returns +10%,-10%; sample std=sqrt(.02).
        expected = {"total_return":-.01,"volatility":sqrt(.02),"max_drawdown":.1,
                    "turnover":1.5,"costs":5}
        for name,value in expected.items():
            self.assertAlmostEqual(result.values[name],value)
        flat = evaluator.evaluate(portfolio(equity([100,100,100], [0,0,0],[0,0,0])))
        self.assertTrue(all(value==0 for value in flat.values.values()))

    def test_drawdown_tracks_rolling_peak_and_recovery(self):
        result = PortfolioScores("UTC day","USD").evaluate(portfolio(
            equity([100,150,90,120],[0,1,0,0],[0,0,0,0])))
        self.assertAlmostEqual(result.values["max_drawdown"],.4)
        self.assertAlmostEqual(result.values["total_return"],.2)

    def test_portfolio_rejects_invalid_or_unordered_evidence(self):
        evaluator = PortfolioScores("UTC day","USD")
        points = equity([100,110,99])
        invalid = [(), points[:2], tuple(reversed(points)),
                   (points[0],points[1],points[1]), equity([100,0,99]),
                   equity([100,float("nan"),99]), equity([100,float("inf"),99]),
                   equity([100,110,99],[-1,1,0.5]), equity([100,110,99],[0,-1,0.5]),
                   equity([100,110,99],costs=[0,2,-1]), equity([100,110,99],costs=[1,2,3]),
                   equity([100,110,99],turnover=[0.1,1,0.5])]
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluator.evaluate(portfolio(rows))
        for params in (("", "USD"), ("day",""), ("day",None)):
            with self.assertRaises(ValueError):
                PortfolioScores(*params)

    def test_no_mixed_evidence_and_metadata(self):
        ctx = EvaluationContext(START+10*DAY, PredictionBatch((prediction(0,.5),)),
                                (label(0,1),), equity([100,110,99]))
        for evaluator in (ReturnErrors(), DirectionScores(), PortfolioScores("day","USD")):
            self.assertIsInstance(evaluator, Evaluator)
            self.assertFalse(evaluator.manifest.network_required)
            self.assertTrue(all(m.minimum_samples>0 and m.unit and m.direction in ("higher","lower")
                                and m.missing_policy=="reject" for m in evaluator.metadata.metrics))
            with self.assertRaises(ValueError):
                evaluator.evaluate(ctx)


if __name__ == "__main__":
    unittest.main()
