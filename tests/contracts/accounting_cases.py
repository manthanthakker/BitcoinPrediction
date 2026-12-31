"""Hand-calculated accounting fixtures, no network or live transactions."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import unittest

from finthesis.core.contracts import Signal
from finthesis.engine.backtest.accounting import (
    AccountingConfig, AccountingError, CloseMark, CorporateAction, OpenQuote, simulate_accounting,
)
from finthesis.engine.backtest.replay import ScheduledIntent, TradingSession

START = datetime(2024,1,2,14,30,tzinfo=timezone.utc)
DAY = timedelta(days=1)
HOUR = timedelta(hours=1)
ASSET = "TEST"
SESSIONS = tuple(TradingSession(START+i*DAY,START+i*DAY+6*HOUR) for i in range(3))
CONFIG = AccountingConfig(ASSET, START+4*DAY, Decimal("1000"), "USD", 100, 100)


def intent(decision_at, execution_at, weight, asset=ASSET):
    return ScheduledIntent(Signal(asset,decision_at,weight),execution_at)


def prices(sessions, open_values, close_values, delay=timedelta()):
    return (
        tuple(OpenQuote(ASSET,s.open_at,s.open_at,p) for s,p in zip(sessions,open_values)),
        tuple(CloseMark(ASSET,s.close_at,s.close_at+delay,p) for s,p in zip(sessions,close_values)),
    )


def simulate(sessions, intents, open_values, close_values, config=CONFIG, **kwargs):
    opens, marks = prices(sessions,open_values,close_values)
    return simulate_accounting(sessions,intents,opens,marks,config,**kwargs)


class AccountingTests(unittest.TestCase):
    def test_buy_sell_hand_calculated_fees_and_slippage(self):
        sessions = SESSIONS[:2]
        intents = (intent(START-HOUR,START,1),
                   intent(sessions[0].close_at,sessions[1].open_at,0))
        result = simulate(sessions,intents,[100,110],[105,120])
        buy,sell = result.fills
        self.assertEqual((buy.side,buy.quantity,buy.fill_price,buy.fee,buy.slippage),
                         ("buy",Decimal("9"),Decimal("101"),Decimal("9.09"),Decimal("9")))
        self.assertEqual((sell.side,sell.quantity,sell.fill_price,sell.fee,sell.slippage),
                         ("sell",Decimal("9"),Decimal("108.90"),Decimal("9.801"),Decimal("9.90")))
        baseline, first, second = result.ledger
        self.assertEqual(baseline.equity,Decimal("1000"))
        self.assertEqual(first.cash,Decimal("81.91"))
        self.assertEqual(first.equity,Decimal("1026.91"))
        self.assertEqual(second.cash,Decimal("1052.209"))
        self.assertEqual(second.equity,second.cash)
        self.assertEqual(second.quantity,0)
        self.assertEqual(second.exposure,0)
        self.assertEqual(first.turnover,Decimal(".909"))
        self.assertEqual(first.costs,Decimal("18.09"))
        self.assertEqual(second.costs,Decimal("19.701"))
        points = result.equity_points()
        self.assertEqual(points[0].turnover,0)
        self.assertEqual(points[0].costs,0)
        self.assertAlmostEqual(points[-1].equity,1052.209)
        self.assertEqual([d.status for d in result.dispositions],["filled","filled"])

    def test_adverse_tick_rounding_and_fractional_lot(self):
        session = SESSIONS[:1]
        config = replace(CONFIG,initial_cash="100",fee_bps=0,slippage_bps=0,
                         price_tick="0.05",quantity_lot="0.1")
        result = simulate(session,(intent(START-HOUR,START,1),),["9.91"],["9.91"],config)
        fill = result.fills[0]
        self.assertEqual(fill.fill_price,Decimal("9.95"))
        self.assertEqual(fill.quantity,Decimal("10.0"))
        self.assertEqual(result.ledger[-1].cash,Decimal("0.50"))
        self.assertEqual(result.ledger[-1].equity,Decimal("99.60"))

    def test_split_and_dividend_credit_carried_shares_before_trade(self):
        config = replace(CONFIG,fee_bps=0,slippage_bps=0,corporate_action_policy="effective_open_proxy")
        actions = (
            CorporateAction(ASSET,SESSIONS[1].open_at,SESSIONS[0].close_at,"split_ratio",2),
            CorporateAction(ASSET,SESSIONS[1].open_at,SESSIONS[0].close_at,"cash_dividend_per_share",1),
        )
        intents = (intent(START-HOUR,START,1),intent(SESSIONS[0].close_at,SESSIONS[1].open_at,0))
        result = simulate(SESSIONS[:2],intents,[100,49],[100,49],config,corporate_actions=actions)
        baseline, first, second = result.ledger
        self.assertEqual(first.quantity,10)
        self.assertEqual(second.split_ratio,2)
        self.assertEqual(second.dividend_income,20)
        self.assertEqual(result.fills[-1].quantity,20)
        self.assertEqual(second.equity,baseline.equity)
        # Buying on the action open does not receive the carried-position dividend.
        result = simulate(SESSIONS[:2],(intent(SESSIONS[0].close_at,SESSIONS[1].open_at,1),),
                          [100,49],[100,49],config,corporate_actions=actions)
        self.assertEqual(result.ledger[-1].dividend_income,0)

    def test_odd_lot_reverse_split_liquidated_when_target_cash(self):
        config = replace(CONFIG,fee_bps=0,slippage_bps=0,corporate_action_policy="effective_open_proxy")
        action = CorporateAction(ASSET,SESSIONS[1].open_at,SESSIONS[0].close_at,"split_ratio","0.25")
        intents = (intent(START-HOUR,START,1),intent(SESSIONS[0].close_at,SESSIONS[1].open_at,0))
        result = simulate(SESSIONS[:2],intents,[100,400],[100,400],config,corporate_actions=(action,))
        self.assertEqual(result.fills[1].quantity,Decimal("2.50"))
        self.assertEqual(result.ledger[-1].cash,Decimal("1000"))
        self.assertEqual(result.ledger[-1].quantity,0)

    def test_cash_yield_actual_elapsed_and_no_costs(self):
        session = (TradingSession(START,START+DAY),)
        config = replace(CONFIG,fee_bps=0,slippage_bps=0,annual_cash_yield="0.365")
        result = simulate(session,(),[100],[100],config)
        self.assertEqual(result.ledger[-1].cash_yield,Decimal("1.000"))
        self.assertEqual(result.ledger[-1].equity,Decimal("1001.000"))
        self.assertEqual(result.ledger[-1].costs,0)

    def test_latest_prior_intent_supersedes_and_terminal_recorded(self):
        session = SESSIONS[:1]
        intents = (intent(START-2*HOUR,START,1),intent(START-HOUR,START,0),
                   intent(session[0].close_at,None,1))
        result = simulate(session,intents,[100],[100])
        self.assertEqual(result.fills,())
        self.assertEqual([d.status for d in result.dispositions],["superseded","no_trade","terminal"])
        self.assertEqual(result.ledger[-1].equity,CONFIG.initial_cash)

    def test_reject_same_bar_skipped_open_closed_session_duplicate_and_asset(self):
        sessions = SESSIONS[:2]
        with self.assertRaises(ValueError):
            intent(START,START,1)
        for invalid in (
            (intent(START-HOUR,sessions[1].open_at,1),),
            (intent(START-HOUR,START+HOUR,1),),
            (intent(START-HOUR,None,1),),
            (intent(START-HOUR,START,1),intent(START-HOUR,START,0)),
            (intent(START-HOUR,START,1,asset="OTHER"),),
        ):
            with self.subTest(invalid=invalid),self.assertRaises(AccountingError):
                simulate(sessions,invalid,[100,100],[100,100])

    def test_open_evidence_delayed_missing_or_duplicate_fails(self):
        sessions = SESSIONS[:1]
        opens, marks = prices(sessions,[100],[101])
        intents = (intent(START-HOUR,START,1),)
        for evidence in ((), opens+opens, (replace(opens[0],available_at=START+HOUR),)):
            with self.subTest(evidence=evidence),self.assertRaises(AccountingError):
                simulate_accounting(sessions,intents,evidence,marks,CONFIG)
        late_mark = replace(marks[0],available_at=CONFIG.as_of+HOUR)
        with self.assertRaisesRegex(AccountingError,"unavailable"):
            simulate_accounting(sessions,intents,opens,(late_mark,),CONFIG)
        delayed_mark = replace(marks[0],available_at=marks[0].at+HOUR)
        result = simulate_accounting(sessions,intents,opens,(delayed_mark,),CONFIG)
        self.assertEqual(result.ledger[-1].available_at,delayed_mark.available_at)

    def test_action_scope_policy_and_late_availability_fails(self):
        sessions = SESSIONS[:1]
        action = CorporateAction(ASSET,START,START-HOUR,"split_ratio",2)
        with self.assertRaisesRegex(AccountingError,"policy"):
            simulate(sessions,(),[100],[100],corporate_actions=(action,))
        config = replace(CONFIG,corporate_action_policy="effective_open_proxy")
        for actions in ((action,action),(replace(action,effective_at=START+HOUR),),
                        (replace(action,available_at=START+HOUR),)):
            with self.subTest(actions=actions),self.assertRaises(AccountingError):
                simulate(sessions,(),[100],[100],config,corporate_actions=actions)

    def test_invalid_inputs_exposure_and_no_leverage(self):
        for update in ({"initial_cash":0},{"quantity_lot":0},{"price_tick":0},
                       {"fee_bps":-1},{"slippage_bps":10000},{"fee_bps":True},
                       {"annual_cash_yield":float("nan")}):
            with self.subTest(update=update),self.assertRaises(AccountingError):
                replace(CONFIG,**update)
        for bad in (0, -1, float("nan"), float("inf"),True):
            with self.assertRaises(AccountingError):
                OpenQuote(ASSET,START,START,bad)
        for weight in (-1,1.1,float("nan")):
            with self.assertRaises(ValueError):
                intent(START-HOUR,START,weight)
        result = simulate(SESSIONS[:2],(intent(START-HOUR,START,.5),),
                          [100,100],[100,200],CONFIG)
        self.assertTrue(all(row.cash>=0 and row.quantity>=0 and 0<=row.exposure<=1
                            for row in result.ledger))
        # Huge price increase at close never influences same-open share count.
        alternate = simulate(SESSIONS[:2],(intent(START-HOUR,START,.5),),
                             [100,100],[1000,1],CONFIG)
        self.assertEqual(result.fills,alternate.fills)


if __name__ == "__main__":
    unittest.main()
