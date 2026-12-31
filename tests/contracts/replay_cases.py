"""Golden, dependency-free runtime tests with synthetic historical providers."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import unittest

from finthesis.components.datasets.local import LocalBars, SessionCalendar, SyntheticBars
from finthesis.components.features import SMA, VolumeSMA
from finthesis.components.strategies import BuyAndHold, SMALongCash
from finthesis.core.contracts import (
    DataRequest, DatasetSnapshot, FeatureBatch, Observation, Signal,
)
from finthesis.engine.backtest.replay import (
    ReplayConfig, ReplayDataError, ScheduledIntent, TradingSession, replay, utc_daily_sessions,
)

UTC = timezone.utc
D = datetime(2024, 1, 2, tzinfo=UTC)
DAY = timedelta(days=1)
MINUTE = timedelta(minutes=1)


def row(at, price=100, asset="BTC-USD", delay=timedelta(0)):
    return Observation(asset, at, at+delay, {
        "open":price, "high":price+1, "low":price-1, "close":price, "volume":10,
    })


def provider(rows, **kwargs):
    return LocalBars(rows, source_revision="fixture", source_sha256="0"*64, license="MIT",
                     price_unit="USD", volume_unit="units", **kwargs)


def config(*, start=D, end=D+5*DAY, warmup=D, delay=timedelta(0), assets=("BTC-USD",)):
    return ReplayConfig(assets, "utc_daily", warmup, start, end, end,
                        utc_daily_sessions(warmup, end), delay)


class SpyProvider:
    def __init__(self, data):
        self.data = data
        self.requests = []

    def snapshot(self, request):
        self.requests.append(request)
        return self.data.snapshot(request)


class SpyStrategy:
    def __init__(self, strategy):
        self.strategy = strategy
        self.contexts = []

    def signal(self, context):
        self.contexts.append(context)
        return self.strategy.signal(context)


class ReplayTests(unittest.TestCase):
    def test_utc_golden_warmup_and_strictly_future_open(self):
        bars = [row(D+i*DAY, price) for i, price in enumerate((100,102,98,105,107))]
        spy_data = SpyProvider(provider(bars))
        strategy = SpyStrategy(SMALongCash("BTC-USD", window=2))
        cfg = config(start=D+DAY)
        result = replay(spy_data, (SMA(2),), strategy, cfg)
        self.assertEqual([i.signal.target_weight for i in result], [1.0,0.0,1.0,1.0])
        self.assertEqual([i.signal.decision_at for i in result],
                         [D+i*DAY for i in range(1,5)])
        self.assertEqual([i.execution_at for i in result],
                         [D+2*DAY,D+3*DAY,None,None])
        self.assertEqual(len(spy_data.requests),4)
        self.assertEqual([request.as_of for request in spy_data.requests],
                         [intent.signal.decision_at for intent in result])
        for request, ctx in zip(spy_data.requests, strategy.contexts):
            self.assertEqual(request.start,D)
            self.assertEqual(request.end,ctx.decision_at+timedelta(microseconds=1))
            self.assertTrue(all(r.available_at <= ctx.decision_at for r in ctx.features.rows))

    def test_future_injection_prefix_invariance(self):
        rows = [row(D+i*DAY,100+i) for i in range(6)]
        cfg = config(end=D+4*DAY)
        short = provider(rows[:4])
        changed = provider(rows[:4]+[row(D+4*DAY,900),row(D+5*DAY,1e3)])
        a = replay(short,(SMA(2),),SMALongCash("BTC-USD",window=2),cfg)
        b = replay(changed,(SMA(2),),SMALongCash("BTC-USD",window=2),cfg)
        self.assertEqual(a,b)
        long = replay(provider(rows),(SMA(2),),SMALongCash("BTC-USD",window=2),config(end=D+6*DAY))
        self.assertEqual(tuple(i.signal for i in a),tuple(i.signal for i in long[:len(a)]))

    def test_delayed_bar_and_missing_expected_close_fail_closed(self):
        cfg = config(end=D+3*DAY, delay=MINUTE)
        valid = [row(D+i*DAY, delay=MINUTE) for i in range(3)]
        good = replay(provider(valid,delivery_delay=MINUTE),(),BuyAndHold("BTC-USD"),cfg)
        self.assertEqual(good[0].signal.decision_at,D+MINUTE)
        self.assertEqual(good[0].execution_at,D+DAY)
        delayed = [valid[0],row(D+DAY,delay=2*MINUTE),valid[2]]
        for rows in (delayed, [valid[0],valid[2]]):
            with self.assertRaisesRegex(ReplayDataError,"Missing expected bar"):
                replay(provider(rows,delivery_delay=MINUTE),(),BuyAndHold("BTC-USD"),cfg)
        # Before provider's declared delivery deadline, an empty/short snapshot
        # still cannot justify a stale decision or reused close.
        before_release = replace(cfg,decision_delay=timedelta(0))
        with self.assertRaisesRegex(ReplayDataError,"Missing or unavailable"):
            replay(provider(valid,delivery_delay=MINUTE),(),BuyAndHold("BTC-USD"),before_release)

    def test_equity_weekend_holiday_early_close_and_next_open(self):
        def t(day,hour,minute=0):
            return datetime(2024,1,day,hour,minute,tzinfo=UTC)
        friday = TradingSession(t(12,14,30),t(12,21))
        tuesday = TradingSession(t(16,14,30),t(16,18))  # synthetic early close
        wednesday = TradingSession(t(17,14,30),t(17,21))
        sessions = (friday,tuesday,wednesday)
        start,end = t(12,0),t(18,0)
        schedule = SessionCalendar("synthetic_exchange",start,end,
                                   tuple(s.close_at for s in sessions),MINUTE)
        rows = [row(s.close_at,100+i,"EQUITY",MINUTE) for i,s in enumerate(sessions)]
        cfg = ReplayConfig(("EQUITY",),schedule.id,start,start,end,end,sessions,MINUTE)
        intents = replay(provider(rows,calendar=schedule),(),BuyAndHold("EQUITY"),cfg)
        self.assertEqual([intent.execution_at for intent in intents],[tuesday.open_at,wednesday.open_at,None])
        self.assertEqual([intent.signal.decision_at for intent in intents],
                         [session.close_at+MINUTE for session in sessions])
        with self.assertRaisesRegex(ReplayDataError,"Missing expected bar"):
            replay(provider(rows[::2],calendar=schedule),(),BuyAndHold("EQUITY"),cfg)

    def test_partial_terminal_session_excluded_from_execution(self):
        # The next open lies before end, but its close is outside the
        # valuation interval. It cannot be handed to full-session accounting.
        first = TradingSession(D+8*timedelta(hours=1),D+16*timedelta(hours=1))
        second = TradingSession(D+DAY+8*timedelta(hours=1),D+DAY+16*timedelta(hours=1))
        end = D+DAY+12*timedelta(hours=1)
        calendar = SessionCalendar("exchange",D,D+2*DAY,
                                   (first.close_at,second.close_at))
        cfg = ReplayConfig(("BTC-USD",),calendar.id,D,D,end,end,(first,second))
        bars = provider([row(first.close_at),row(second.close_at)],calendar=calendar)
        result = replay(bars,(),BuyAndHold("BTC-USD"),cfg)
        self.assertEqual(len(result),1)
        self.assertIsNone(result[0].execution_at)

    def test_feature_deduplication_conflict_wrong_asset_and_availability(self):
        cfg = config(end=D+2*DAY)
        bars = provider([row(D),row(D+DAY)])
        spy = SpyStrategy(BuyAndHold("BTC-USD"))
        replay(bars,(VolumeSMA(1),),spy,cfg)
        latest = spy.contexts[-1].features.rows[-1]
        self.assertEqual(latest.values["volume"],10)
        self.assertEqual(latest.values["volume_sma"],10)
        class BadFeature:
            def __init__(self, mode): self.mode=mode
            def transform(self, context):
                src=context.observations[-1]
                if self.mode=="conflict":
                    return FeatureBatch((Observation(src.asset,src.observed_at,src.available_at,{"close":1}),))
                if self.mode=="future":
                    return FeatureBatch((Observation(src.asset,src.observed_at,context.as_of+DAY,{"x":1}),))
                if self.mode=="foreign":
                    return FeatureBatch((Observation("UNKNOWN",src.observed_at,src.available_at,{"x":1}),))
                return FeatureBatch((src,src))
        for mode, error in (("conflict","Conflicting"),("future","availability"),
                            ("foreign","unknown asset"),("duplicate","duplicate")):
            with self.subTest(mode=mode),self.assertRaisesRegex(ReplayDataError,error):
                replay(bars,(BadFeature(mode),),BuyAndHold("BTC-USD"),cfg)

    def test_provider_scope_mismatch_rejected(self):
        class BadProvider:
            def snapshot(self, request):
                unexpected=replace(request,as_of=request.as_of+DAY)
                return DatasetSnapshot(unexpected,())
        with self.assertRaisesRegex(ReplayDataError,"differs"):
            replay(BadProvider(),(),BuyAndHold("BTC-USD"),config())

    def test_invalid_signals_and_multiasset_weights(self):
        class Allocator:
            def __init__(self, weights, wrong_time=False): self.weights,self.wrong_time=weights,wrong_time
            def signal(self, context):
                at=context.decision_at+(DAY if self.wrong_time else timedelta(0))
                return tuple(Signal(asset,at,weight) for asset,weight in self.weights)
        cfg=config(end=D+DAY,assets=("B","A"))
        bars=provider([row(D,asset="A"),row(D,asset="B")])
        good=replay(bars,(),Allocator((("B",.6),("A",.4))),cfg)
        self.assertEqual([i.signal.asset for i in good],["A","B"])
        for weights,wrong_time in (((("A",1),("B",1)),False),((("A",.2),("A",.3)),False),
                                   ((("C",1),),False),((("A",float("nan")),),False),
                                   ((("A",-.1),),False),((("A",1),),True)):
            with self.subTest(weights=weights),self.assertRaises(ValueError):
                replay(bars,(),Allocator(weights,wrong_time),cfg)
        with self.assertRaisesRegex(ValueError,"strictly later"):
            ScheduledIntent(Signal("A",D,.5),D)

    def test_session_contract_validation(self):
        cfg=config()
        with self.assertRaises(ValueError): TradingSession(D,D)
        with self.assertRaises(ValueError): TradingSession(D.replace(tzinfo=None),D+DAY)
        with self.assertRaisesRegex(ValueError,"calendar day"):
            replace(cfg,sessions=cfg.sessions[1:])
        with self.assertRaisesRegex(ValueError,"nonoverlapping"):
            replace(cfg,sessions=tuple(reversed(cfg.sessions)))
        with self.assertRaisesRegex(ValueError,"crosses the next session"):
            replace(cfg,decision_delay=DAY)
        with self.assertRaises(ValueError): replace(cfg,as_of=cfg.end-DAY)
        sessions=utc_daily_sessions(D+MINUTE,D+DAY+MINUTE)
        self.assertEqual(sessions[0].close_at,D+DAY)
        self.assertEqual(sessions[-1].open_at,D+DAY)

    def test_real_synthetic_fixture_end_to_end(self):
        cfg=config(end=D+7*DAY)
        result=replay(SyntheticBars(),(SMA(2),),SMALongCash("BTC-USD",window=2),cfg)
        self.assertEqual([intent.signal.target_weight for intent in result],[0,1,1,1,1,1,1])
        self.assertIsNone(result[-1].execution_at)


if __name__=="__main__":
    unittest.main()
