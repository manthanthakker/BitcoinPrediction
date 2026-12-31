"""End-to-end offline reference workflow; golden results from hand accounting."""

from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from examples.qqq_sma.run import (
    ASSET, DELAY, WINDOW, generate_fixture, make_policy, run_reference,
)
from finthesis.core.research_spec import ResearchSpec
from finthesis.engine.backtest.metrics import valuation_sessions


class QQQReferenceTests(unittest.TestCase):
    def test_explicit_150_session_warmup_and_no_partial_fill(self):
        fixture = generate_fixture()
        policy = make_policy(fixture)
        complete = valuation_sessions(policy.replay)
        self.assertEqual(len(fixture.sessions), 166)
        self.assertEqual(len(complete), 16)
        self.assertEqual(policy.replay.start, fixture.sessions[WINDOW-1].close_at)
        self.assertEqual(policy.replay.warmup_start, fixture.sessions[0].close_at)
        self.assertLess(fixture.sessions[-1].open_at, policy.replay.end)
        self.assertGreater(fixture.sessions[-1].close_at, policy.replay.end)
        self.assertTrue(any((b.open_at-a.close_at).days >= 2
                            for a, b in zip(fixture.sessions, fixture.sessions[1:])))
        self.assertTrue(any((s.close_at-s.open_at).total_seconds() == 3.5*3600 for s in fixture.sessions))
        for session, quote, mark in zip(fixture.sessions, fixture.opens, fixture.marks):
            self.assertEqual((quote.at, quote.available_at), (session.open_at, session.open_at))
            self.assertEqual((mark.at, mark.available_at), (session.close_at, session.close_at+DELAY))
        with tempfile.TemporaryDirectory() as folder:
            result = run_reference(Path(folder))
        candidate = result.candidate.accounting
        buyhold = result.buy_and_hold.accounting
        cash = result.cash.accounting
        self.assertEqual([fill.side for fill in candidate.fills], ["buy", "sell"])
        buy, sell = candidate.fills
        self.assertEqual(buy.asset, ASSET)
        self.assertEqual(buy.decision_at, fixture.sessions[149].close_at+DELAY)
        self.assertEqual(buy.at, fixture.sessions[150].open_at)
        self.assertEqual(sell.decision_at, fixture.sessions[155].close_at+DELAY)
        self.assertEqual(sell.at, fixture.sessions[156].open_at)
        self.assertEqual(buy.quantity, Decimal("90"))
        self.assertEqual(buy.fill_price, Decimal("110.06"))  # ceil(110 * 1.0005 / .01) * .01
        self.assertEqual(buy.fee, Decimal("9.90540"))  # 90 * 110.06 * .001
        self.assertEqual(sell.quantity, Decimal("90"))
        self.assertEqual(sell.fill_price, Decimal("99.95"))
        self.assertEqual(sell.fee, Decimal("8.99550"))
        self.assertEqual(candidate.ledger[-1].equity, Decimal("9071.19910"))
        self.assertEqual(buyhold.ledger[-1].equity, Decimal("11784.69460"))
        self.assertEqual(cash.ledger[-1].equity, Decimal("10000"))
        self.assertEqual(len(buyhold.fills), 1)
        self.assertEqual(cash.fills, ())
        for arm in (candidate, buyhold, cash):
            self.assertEqual(len(arm.ledger), len(complete)+1)
            self.assertEqual(arm.ledger[0].at, complete[0].open_at)
            self.assertEqual(tuple(point.at for point in arm.ledger[1:]),
                             tuple(s.close_at for s in complete))
            self.assertTrue(all(fill.at > fill.decision_at for fill in arm.fills))
            self.assertTrue(all(fill.at != fixture.sessions[-1].open_at for fill in arm.fills))
            self.assertEqual(arm.dispositions[-1].status, "terminal")
            self.assertIsNone(arm.dispositions[-1].intent.execution_at)
        self.assertEqual(candidate.dispositions[-1].intent.signal.target_weight, 1.0)
        self.assertAlmostEqual(result.candidate.report.metrics["total_return"], -.09288009)
        self.assertAlmostEqual(result.buy_and_hold.report.metrics["total_return"], .17846946)
        self.assertEqual(result.cash.report.metrics["total_return"], 0.0)
        self.assertIsNone(result.cash.report.metrics["sharpe"])

    def test_all_artifacts_identical_across_output_locations(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            first, second = Path(one), Path(two)
            run_reference(first)
            run_reference(second)
            expected = {"bars.csv", "opens.csv", "marks.csv", "research_spec.json", "execution_policy.json",
                        "comparison.json", "comparison.csv", "ledger.csv", "fills.csv", "equity_drawdown.svg"}
            self.assertEqual({item.name for item in first.iterdir()}, expected)
            for name in sorted(expected):
                with self.subTest(name=name):
                    self.assertEqual((first/name).read_bytes(), (second/name).read_bytes())
            report = json.loads((first/"comparison.json").read_text())
            spec = ResearchSpec.from_json((first/"research_spec.json").read_text())
            self.assertEqual(spec.kind, "benchmark")
            self.assertEqual(report["data_status"], "synthetic_only_not_historical_qqq")
            self.assertEqual(report["hashes"]["research_spec"], spec.fingerprint())
            self.assertEqual(report["warmup_sessions"], 149)
            self.assertEqual(report["valuation_periods"], 16)
            self.assertEqual(len(report["experiment_fingerprint"]), 64)
            svg = ElementTree.parse(first/"equity_drawdown.svg")
            self.assertEqual(svg.getroot().tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIn("not historical QQQ", (first/"equity_drawdown.svg").read_text())
            with self.assertRaisesRegex(ValueError, "empty"):
                run_reference(first)

    def test_unavailable_future_bar_mutation_does_not_change_result(self):
        fixture = generate_fixture()
        future = dict(fixture.bars[-1], close=900, high=901, low=129)
        # Source byte hashes change, as expected; settled research evidence must not.
        changed = replace(fixture, bars=fixture.bars[:-1]+(future,),
                          marks=fixture.marks[:-1]+(replace(fixture.marks[-1], price=900),))
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            a = run_reference(Path(one))
            with patch("examples.qqq_sma.run.generate_fixture", return_value=changed):
                b = run_reference(Path(two))
            self.assertEqual(a, b)
            first = json.loads((Path(one)/"comparison.json").read_text())
            second = json.loads((Path(two)/"comparison.json").read_text())
            self.assertNotEqual(first["hashes"]["bars.csv"], second["hashes"]["bars.csv"])
            self.assertEqual(first["arms"], second["arms"])


if __name__ == "__main__":
    unittest.main()
