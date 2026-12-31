"""Independent golden metrics and matched benchmark fixtures."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import sqrt
import unittest

from finthesis.components.datasets.local import SyntheticBars
from finthesis.components.evaluators import PortfolioScores
from finthesis.components.features import SMA
from finthesis.components.strategies import BuyAndHold, Cash, SMALongCash
from finthesis.core.contracts import MetricResult, Signal
from finthesis.engine.backtest.accounting import (
    AccountingConfig, CloseMark, OpenQuote, simulate_accounting,
)
from finthesis.engine.backtest.metrics import (
    Annualization, evaluate_portfolio, run_portfolio_benchmark, valuation_sessions,
)
from finthesis.engine.backtest.replay import (
    ReplayConfig, ScheduledIntent, TradingSession, utc_daily_sessions,
)

UTC=timezone.utc
DAY=timedelta(days=1)
HOUR=timedelta(hours=1)
START=datetime(2024,1,2,14,30,tzinfo=UTC)
ASSET="TEST"
SESSIONS=tuple(TradingSession(START+i*DAY,START+i*DAY+6*HOUR) for i in range(3))
CONFIG=AccountingConfig(ASSET,START+4*DAY,1000,"USD",100,100)
ANNUAL=Annualization("synthetic_exchange",252)
EVAL=PortfolioScores("exchange session","USD")


def evidence(sessions, open_prices, close_prices,asset=ASSET):
    return (tuple(OpenQuote(asset,s.open_at,s.open_at,p) for s,p in zip(sessions,open_prices)),
            tuple(CloseMark(asset,s.close_at,s.close_at,p) for s,p in zip(sessions,close_prices)))


def account(sessions=SESSIONS,config=CONFIG,intents=(),opens=(100,100,100),closes=(100,100,100)):
    quotes,marks=evidence(sessions,opens,closes)
    return simulate_accounting(sessions,intents,quotes,marks,config)


class PortfolioMetricTests(unittest.TestCase):
    def test_hand_calculated_buy_sell_returns_costs_risk_and_exposure(self):
        sessions=SESSIONS[:2]
        intents=(ScheduledIntent(Signal(ASSET,START-HOUR,1),START),
                 ScheduledIntent(Signal(ASSET,sessions[0].close_at,0),sessions[1].open_at))
        result=account(sessions,intents=intents,opens=(100,110),closes=(105,120))
        report=evaluate_portfolio(result,sessions,ANNUAL,EVAL)
        m=report.metrics
        self.assertTrue(report.complete)
        # Independent calculation of the known accounting fixture:
        # initial 1000, buy 9 @101 and fee 9.09 -> first close equity 1026.91;
        # sell 9 @108.9 and fee 9.801 -> final equity 1052.209.
        r1=1026.91/1000-1
        r2=1052.209/1026.91-1
        std=abs(r1-r2)/sqrt(2)
        elapsed=(sessions[-1].close_at-sessions[0].open_at).total_seconds()
        self.assertAlmostEqual(m["total_return"],.052209)
        self.assertAlmostEqual(m["period_volatility"],std)
        self.assertAlmostEqual(m["annualized_volatility"],std*sqrt(252))
        self.assertAlmostEqual(m["sharpe"],((r1+r2)/2)/std*sqrt(252))
        self.assertAlmostEqual(m["cagr"],(1052.209/1000)**(365.2425*86400/elapsed)-1,places=6)
        self.assertEqual(m["max_drawdown"],0)
        self.assertAlmostEqual(m["mean_close_exposure"],(945/1026.91)/2)
        self.assertAlmostEqual(m["turnover"],909/1000+980.1/1071.91)
        self.assertAlmostEqual(m["fees"],18.891)
        self.assertAlmostEqual(m["slippage"],18.9)
        self.assertAlmostEqual(m["costs"],37.791)
        self.assertEqual(m["dividend_income"],0)
        self.assertEqual(report.flags,())
        self.assertEqual(report.expected_periods,2)
        self.assertEqual(report.observed_periods,2)
        self.assertEqual(m["total_return"],result.equity_points()[-1].equity/1000-1)

    def test_zero_volatility_and_single_period_risk_flags(self):
        result=account()
        report=evaluate_portfolio(result,SESSIONS,replace(ANNUAL,annual_risk_free_rate=.05),EVAL)
        self.assertTrue(report.complete)
        self.assertEqual(report.metrics["total_return"],0)
        self.assertEqual(report.metrics["annualized_volatility"],0)
        self.assertEqual(report.metrics["cagr"],0)
        self.assertIsNone(report.metrics["sharpe"])
        self.assertIn("sharpe_undefined_zero_volatility",report.flags)
        one=evaluate_portfolio(account(SESSIONS[:1]),SESSIONS[:1],ANNUAL,EVAL)
        self.assertTrue(one.complete)
        self.assertIsNone(one.metrics["period_volatility"])
        self.assertIsNone(one.metrics["sharpe"])
        self.assertEqual(one.metrics["total_return"],0)
        self.assertIn("insufficient_periods_for_sample_risk",one.flags)

    def test_incomplete_periods_flagged_no_metrics_and_invalid_roster_rejected(self):
        result=account()
        stale=replace(result,ledger=(result.ledger[0],result.ledger[1],result.ledger[3]))
        report=evaluate_portfolio(stale,SESSIONS,ANNUAL,EVAL)
        self.assertFalse(report.complete)
        self.assertEqual(report.missing_periods,(SESSIONS[1].close_at,))
        self.assertEqual(report.observed_periods,2)
        self.assertTrue(all(value is None for value in report.metrics.values()))
        self.assertIn("incomplete_periods",report.flags)
        invalid=(replace(result,ledger=result.ledger[1:]),
                 replace(result,ledger=result.ledger[:2]+result.ledger[1:]),
                 replace(result,ledger=result.ledger[:2]+(replace(result.ledger[2],at=SESSIONS[1].open_at),)+result.ledger[3:]),
                 replace(result,ledger=result.ledger[:-1]+(replace(result.ledger[-1],available_at=CONFIG.as_of+DAY),)))
        for bad in invalid:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                evaluate_portfolio(bad,SESSIONS,ANNUAL,EVAL)
        with self.assertRaisesRegex(ValueError,"UTC daily"):
            evaluate_portfolio(result,SESSIONS,Annualization("utc_daily",365),EVAL)

    def test_risk_free_conversion_and_drawdown(self):
        cfg=replace(CONFIG,fee_bps=0,slippage_bps=0)
        intents=(ScheduledIntent(Signal(ASSET,START-HOUR,1),START),)
        result=account(config=cfg,intents=intents,opens=(100,120,90),closes=(120,90,108))
        r=[.2,-.25,.2]
        mean=sum(r)/3
        sd=sqrt(sum((v-mean)**2 for v in r)/2)
        annual=replace(ANNUAL,annual_risk_free_rate=.05)
        report=evaluate_portfolio(result,SESSIONS,annual,EVAL)
        self.assertAlmostEqual(report.metrics["max_drawdown"],.25)
        self.assertAlmostEqual(report.metrics["sharpe"],(mean-((1.05)**(1/252)-1))/sd*sqrt(252))

    def test_custom_evaluator_and_conflicting_metric_rejected(self):
        class Extra:
            def __init__(self,name): self.name=name
            def evaluate(self,ctx): return MetricResult({self.name:len(ctx.equity)-1})
        result=account()
        report=evaluate_portfolio(result,SESSIONS,ANNUAL,EVAL,additional_evaluators=(Extra("count"),))
        self.assertEqual(report.additional_metrics,{"count":3.0})
        with self.assertRaises(TypeError):
            report.metrics["total_return"]=10
        for name in ("total_return","volatility","cagr"):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,"Duplicate"):
                evaluate_portfolio(result,SESSIONS,ANNUAL,EVAL,additional_evaluators=(Extra(name),))
        with self.assertRaises(ValueError):
            evaluate_portfolio(result,SESSIONS,ANNUAL,Extra("bad"))
        with self.assertRaisesRegex(ValueError,"currency mismatch"):
            evaluate_portfolio(result,SESSIONS,ANNUAL,PortfolioScores("exchange session","EUR"))
        class BadRisk:
            def evaluate(self,ctx):
                values=dict(EVAL.evaluate(ctx).values)
                values["volatility"]=.5
                return MetricResult(values)
        with self.assertRaisesRegex(ValueError,"risk conventions"):
            evaluate_portfolio(result,SESSIONS,ANNUAL,BadRisk())

    def test_matched_benchmark_uses_same_full_roster_and_snapshots(self):
        start=datetime(2024,1,2,tzinfo=UTC)
        end=start+5*DAY
        asset="BTC-USD"
        cfg=ReplayConfig((asset,),"utc_daily",start,start,end,end,utc_daily_sessions(start,end))
        sessions=valuation_sessions(cfg)
        acc=AccountingConfig(asset,end,1000,"USD",0,0,quantity_lot=1)
        quotes,marks=evidence(sessions,tuple(99+i for i in range(5)),
                              tuple(100+i for i in range(5)),asset)
        class Spy:
            def __init__(self):
                self.provider=SyntheticBars()
                self.requests=[]
            def snapshot(self,request):
                self.requests.append(request)
                return self.provider.snapshot(request)
        provider=Spy()
        result=run_portfolio_benchmark(provider,(SMA(2),),SMALongCash(asset,window=2),
                        Cash(asset),BuyAndHold(asset),cfg,acc,quotes,marks,
                        Annualization("utc_daily",365),PortfolioScores("UTC day","USD"))
        self.assertEqual(len(provider.requests),len(sessions)) # not three histories
        rosters=[]
        for arm in (result.candidate,result.cash,result.buy_and_hold):
            self.assertTrue(arm.report.complete)
            self.assertEqual(arm.report.observed_periods,5)
            self.assertEqual(arm.accounting.config,acc)
            rosters.append(tuple(p.at for p in arm.accounting.ledger))
            self.assertTrue(all(fill.at<end for fill in arm.accounting.fills))
        self.assertEqual(rosters[0],rosters[1])
        self.assertEqual(rosters[1],rosters[2])
        self.assertEqual(rosters[0],(sessions[0].open_at,*[s.close_at for s in sessions]))
        self.assertEqual(result.cash.report.metrics["total_return"],0)
        self.assertGreater(result.buy_and_hold.report.metrics["total_return"],
                           result.candidate.report.metrics["total_return"])
        self.assertGreater(result.candidate.report.metrics["total_return"],0)
        self.assertEqual(result.cash.accounting.fills,())
        self.assertEqual(result.buy_and_hold.accounting.fills[0].at,start+DAY)
        self.assertEqual(result.candidate.accounting.fills[0].at,start+2*DAY)
        with self.assertRaisesRegex(ValueError,"unexpected decision cohort"):
            run_portfolio_benchmark(provider,(),BuyAndHold(asset),BuyAndHold(asset),
                                    BuyAndHold(asset),cfg,acc,quotes,marks,
                                    Annualization("utc_daily",365),PortfolioScores("UTC day","USD"))

    def test_annualization_requires_explicit_valid_conventions(self):
        for args in (("",252),("x",0),("x",float("nan")),("x",252,0),("x",252,365,-1)):
            with self.subTest(args=args),self.assertRaises(ValueError):
                Annualization(*args)


if __name__=="__main__":
    unittest.main()
