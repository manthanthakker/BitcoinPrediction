"""Offline, single-asset long/cash simulation over scheduled future opens.

This is not a broker or live-order interface. Scheduled intents never carry
prices. The caller supplies independently timestamped open quote evidence
and close mark evidence; an open embedded in a later-released daily OHLCV
record is not an executable quote unless its own availability is attested.

Prices and quantities are simulated with Decimal arithmetic; cash/fees are
not rounded to currency cents. A buy rounds execution price up to the tick,
a sell down, and normal trade quantities round down to the lot. Fractional
shares created by a split carry through; a full cash exit may liquidate the
residual exactly, an explicit odd-lot assumption. No leverage or shorting.
"""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Context, Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from math import isfinite
from typing import Iterable, Literal

from ...core.contracts import EquityPoint
from .replay import ScheduledIntent, TradingSession

ZERO = Decimal("0")
ONE = Decimal("1")
BPS = Decimal("10000")
YEAR_SECONDS = Decimal("31536000")
Number = Decimal | str | int | float


class AccountingError(ValueError):
    """Inconsistent execution evidence or unsupported accounting assumption."""


def _instant(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise AccountingError("Expected timezone-aware timestamp")
    return value.astimezone(timezone.utc)


def _number(value: Number, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, int, float)):
        raise AccountingError(f"{name} must be finite numeric")
    try:
        number = Decimal(str(value))
        # EquityPoint and the downstream metric interface use finite floats.
        if not number.is_finite() or not isfinite(float(number)) or (number and float(number) == 0):
            raise AccountingError(f"{name} must be finite and representable")
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise AccountingError(f"{name} must be finite and representable") from error
    return number


def _asset(asset: str) -> None:
    if not isinstance(asset, str) or not asset.strip():
        raise AccountingError("Expected a nonempty asset")


def _floor_lot(value: Decimal, lot: Decimal) -> Decimal:
    return (value / lot).to_integral_value(rounding=ROUND_FLOOR) * lot


@dataclass(frozen=True)
class OpenQuote:
    asset: str
    at: datetime
    available_at: datetime
    price: Decimal

    def __post_init__(self) -> None:
        _asset(self.asset)
        object.__setattr__(self, "at", _instant(self.at))
        object.__setattr__(self, "available_at", _instant(self.available_at))
        object.__setattr__(self, "price", _number(self.price, "open price"))
        if self.available_at < self.at or self.price <= ZERO:
            raise AccountingError("Open availability cannot precede quote; price must be positive")


@dataclass(frozen=True)
class CloseMark:
    asset: str
    at: datetime
    available_at: datetime
    price: Decimal

    def __post_init__(self) -> None:
        _asset(self.asset)
        object.__setattr__(self, "at", _instant(self.at))
        object.__setattr__(self, "available_at", _instant(self.available_at))
        object.__setattr__(self, "price", _number(self.price, "close price"))
        if self.available_at < self.at or self.price <= ZERO:
            raise AccountingError("Close availability cannot precede mark; price must be positive")


@dataclass(frozen=True)
class CorporateAction:
    """Raw/unadjusted-price action effective at a session open.

    Dividends use a declared effective-open cash-credit proxy (not an actual
    payment-date ledger). Entitlement is carried shares after any same-open
    split, before that session's simulated fills. Split ratio is new shares
    per old share; dividends are currency units per post-split share.
    """

    asset: str
    effective_at: datetime
    available_at: datetime
    kind: Literal["split_ratio", "cash_dividend_per_share"]
    value: Decimal

    def __post_init__(self) -> None:
        _asset(self.asset)
        object.__setattr__(self, "effective_at", _instant(self.effective_at))
        object.__setattr__(self, "available_at", _instant(self.available_at))
        object.__setattr__(self, "value", _number(self.value, "corporate action value"))
        if self.kind not in ("split_ratio", "cash_dividend_per_share") or self.value <= ZERO:
            raise AccountingError("Expected supported corporate action with positive value")


@dataclass(frozen=True)
class AccountingConfig:
    asset: str
    as_of: datetime
    initial_cash: Decimal
    currency: str
    fee_bps: Decimal
    slippage_bps: Decimal
    price_tick: Decimal = Decimal("0.01")
    quantity_lot: Decimal = ONE
    annual_cash_yield: Decimal = ZERO
    corporate_action_policy: Literal["none", "effective_open_proxy"] = "none"

    def __post_init__(self) -> None:
        _asset(self.asset)
        object.__setattr__(self, "as_of", _instant(self.as_of))
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise AccountingError("Explicit settlement currency required")
        for name in ("initial_cash", "fee_bps", "slippage_bps", "price_tick",
                     "quantity_lot", "annual_cash_yield"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if min(self.initial_cash, self.price_tick, self.quantity_lot) <= ZERO:
            raise AccountingError("Cash, tick, and lot must be positive")
        if not ZERO <= self.fee_bps < BPS or not ZERO <= self.slippage_bps < BPS:
            raise AccountingError("Fee and slippage bps must be in [0, 10000)")
        if self.annual_cash_yield < ZERO:
            raise AccountingError("Annual cash yield must be nonnegative")
        if self.corporate_action_policy not in ("none", "effective_open_proxy"):
            raise AccountingError("Unknown corporate action policy")


@dataclass(frozen=True)
class SimulatedFill:
    asset: str
    decision_at: datetime
    at: datetime
    side: Literal["buy", "sell"]
    quantity: Decimal
    reference_price: Decimal
    fill_price: Decimal
    fee: Decimal
    slippage: Decimal
    turnover: Decimal

    @property
    def notional(self) -> Decimal:
        with localcontext(Context(prec=34, rounding=ROUND_HALF_EVEN)):
            return self.quantity * self.fill_price


@dataclass(frozen=True)
class IntentDisposition:
    intent: ScheduledIntent
    status: Literal["filled", "no_trade", "superseded", "terminal"]


@dataclass(frozen=True)
class LedgerPoint:
    at: datetime
    available_at: datetime
    cash: Decimal
    quantity: Decimal
    mark_price: Decimal | None
    equity: Decimal
    exposure: Decimal
    turnover: Decimal = ZERO
    fees: Decimal = ZERO
    slippage: Decimal = ZERO
    dividend_income: Decimal = ZERO
    cash_yield: Decimal = ZERO
    split_ratio: Decimal = ONE

    @property
    def costs(self) -> Decimal:
        with localcontext(Context(prec=34, rounding=ROUND_HALF_EVEN)):
            return self.fees + self.slippage


@dataclass(frozen=True)
class AccountingResult:
    config: AccountingConfig
    fills: tuple[SimulatedFill, ...]
    ledger: tuple[LedgerPoint, ...]
    dispositions: tuple[IntentDisposition, ...]

    def equity_points(self) -> tuple[EquityPoint, ...]:
        """Settled net-equity points for F03.3; costs already affect equity."""
        if any(point.available_at > self.config.as_of for point in self.ledger):
            raise AccountingError("Ledger evidence not settled at accounting cutoff")
        return tuple(EquityPoint(point.at, float(point.equity), float(point.turnover),
                                 float(point.costs)) for point in self.ledger)


def _index_prices(prices: Iterable[OpenQuote | CloseMark], expected: set[datetime],
                  asset: str, kind: type) -> dict[datetime, OpenQuote | CloseMark]:
    indexed = {}
    for price in prices:
        if not isinstance(price, kind) or price.asset != asset or price.at not in expected:
            raise AccountingError("Price evidence outside requested asset/session scope")
        if price.at in indexed:
            raise AccountingError("Duplicate price evidence")
        indexed[price.at] = price
    if indexed.keys() != expected:
        raise AccountingError("Missing required session price evidence")
    return indexed


def _schedule_intents(intents: tuple[ScheduledIntent, ...], sessions: tuple[TradingSession, ...],
                      config: AccountingConfig
                      ) -> tuple[dict[datetime, ScheduledIntent], dict[int, str]]:
    opens = tuple(session.open_at for session in sessions)
    scheduled: dict[datetime, ScheduledIntent] = {}
    status = {}
    seen = set()
    for index, intent in enumerate(intents):
        if not isinstance(intent, ScheduledIntent) or intent.signal.asset != config.asset:
            raise AccountingError("Intent outside configured single-asset scope")
        decision = intent.signal.decision_at
        if decision > config.as_of or decision in seen:
            raise AccountingError("Intent decision after cutoff or duplicate decision timestamp")
        seen.add(decision)
        next_index = bisect_right(opens, decision)
        future = opens[next_index] if next_index < len(opens) else None
        if intent.execution_at != future:
            raise AccountingError("Intent does not target the next eligible session open")
        if future is None:
            status[index] = "terminal"
            continue
        old = scheduled.get(future)
        if old is None or decision > old.signal.decision_at:
            scheduled[future] = intent
    winner_ids = {id(intent) for intent in scheduled.values()}
    for index, intent in enumerate(intents):
        if index not in status and id(intent) not in winner_ids:
            status[index] = "superseded"
    return scheduled, status


def _actions_index(actions: Iterable[CorporateAction], opens: set[datetime],
                   config: AccountingConfig) -> dict[datetime, dict[str, Decimal]]:
    result: dict[datetime, dict[str, Decimal]] = {}
    for action in actions:
        if config.corporate_action_policy == "none":
            raise AccountingError("Corporate actions require an explicit effective-open proxy policy")
        if not isinstance(action, CorporateAction) or action.asset != config.asset or action.effective_at not in opens:
            raise AccountingError("Corporate action outside requested asset/session scope")
        if action.available_at > action.effective_at:
            raise AccountingError("Corporate action unavailable at effective session open")
        by_kind = result.setdefault(action.effective_at, {})
        if action.kind in by_kind:
            raise AccountingError("Duplicate corporate action")
        by_kind[action.kind] = action.value
    return result


def _accrue(cash: Decimal, start: datetime, end: datetime, rate: Decimal) -> Decimal:
    # Simple ACT/365 accrual on actual elapsed UTC time between accounting events.
    elapsed = end - start
    seconds = (Decimal(elapsed.days * 86400 + elapsed.seconds)
               + Decimal(elapsed.microseconds) / Decimal("1000000"))
    return cash * rate * seconds / YEAR_SECONDS


def _trade(intent: ScheduledIntent, quote: OpenQuote, cash: Decimal, shares: Decimal,
           config: AccountingConfig) -> tuple[Decimal, Decimal, SimulatedFill | None]:
    pretrade_equity = cash + shares * quote.price
    weight = _number(intent.signal.target_weight, "target weight")
    if pretrade_equity <= ZERO or not ZERO <= weight <= ONE:
        raise AccountingError("Invalid pretrade equity or long/cash exposure target")
    desired = _floor_lot(weight * pretrade_equity / quote.price, config.quantity_lot)
    delta = desired - shares
    if delta == ZERO:
        return cash, shares, None
    buy = delta > ZERO
    rate = config.slippage_bps / BPS
    fee_rate = config.fee_bps / BPS
    slipped = quote.price * (ONE + rate if buy else ONE - rate)
    fill_price = ((slipped / config.price_tick).to_integral_value(
        rounding=ROUND_CEILING if buy else ROUND_FLOOR) * config.price_tick)
    if fill_price <= ZERO:
        raise AccountingError("Adverse rounding produced nonpositive fill price")
    quantity = _floor_lot(abs(delta), config.quantity_lot)
    if buy:
        affordable = _floor_lot(cash / (fill_price * (ONE + fee_rate)), config.quantity_lot)
        quantity = min(affordable, quantity)
    elif weight == ZERO:
        # Explicit liquidation of any post-split odd-lot residual.
        quantity = shares
    else:
        quantity = min(quantity, shares)
    if quantity <= ZERO:
        return cash, shares, None
    notional = quantity * fill_price
    fee = notional * fee_rate
    if buy and notional + fee > cash:
        # Guard finite Decimal division near a lot boundary.
        quantity = max(ZERO, quantity - config.quantity_lot)
        if quantity == ZERO:
            return cash, shares, None
        notional = quantity * fill_price
        fee = notional * fee_rate
    cash = cash - notional - fee if buy else cash + notional - fee
    shares = shares + quantity if buy else shares - quantity
    if cash < ZERO or shares < ZERO:
        raise AccountingError("Accounting breached nonnegative cash or shares")
    fill = SimulatedFill(config.asset, intent.signal.decision_at, quote.at,
                         "buy" if buy else "sell", quantity, quote.price, fill_price,
                         fee, quantity * abs(fill_price - quote.price), notional / pretrade_equity)
    return cash, shares, fill


def simulate_accounting(sessions: Iterable[TradingSession], intents: Iterable[ScheduledIntent],
                        opens: Iterable[OpenQuote], marks: Iterable[CloseMark],
                        config: AccountingConfig, *,
                        corporate_actions: Iterable[CorporateAction] = ()) -> AccountingResult:
    """Simulate full supplied sessions only; reject incomplete/late evidence.

    Supply the execution/valuation sessions, not replay's pre-research
    warm-up schedule. The initial ledger row is at the first open before
    any trades. Close marks are allowed to arrive later than their
    observation time, but must be settled by the explicit accounting cutoff.
    They are reporting evidence, never used to size a trade.
    """
    sessions, intents = tuple(sessions), tuple(intents)
    if not sessions or any(not isinstance(session, TradingSession) for session in sessions):
        raise AccountingError("Expected nonempty explicit trading sessions")
    if any(a.close_at > b.open_at for a, b in zip(sessions, sessions[1:])):
        raise AccountingError("Trading sessions must be chronological and nonoverlapping")
    if sessions[-1].close_at > config.as_of:
        raise AccountingError("Trading session follows accounting cutoff")
    open_times = {session.open_at for session in sessions}
    close_times = {session.close_at for session in sessions}
    quote_index = _index_prices(opens, open_times, config.asset, OpenQuote)
    mark_index = _index_prices(marks, close_times, config.asset, CloseMark)
    for quote in quote_index.values():
        if quote.available_at != quote.at:
            raise AccountingError("Executable opening quote must be available at the scheduled open")
    for mark in mark_index.values():
        if mark.available_at > config.as_of:
            raise AccountingError("Close mark unavailable at accounting cutoff")
    scheduled, status = _schedule_intents(intents, sessions, config)
    actions = _actions_index(corporate_actions, open_times, config)
    indices = {id(intent): i for i, intent in enumerate(intents)}
    fills = []
    with localcontext(Context(prec=34, rounding=ROUND_HALF_EVEN)):
        cash, shares = config.initial_cash, ZERO
        previous = sessions[0].open_at
        ledger = [LedgerPoint(previous, previous, cash, shares, None, cash, ZERO)]
        for session in sessions:
            quote, mark = quote_index[session.open_at], mark_index[session.close_at]
            cash_yield = _accrue(cash, previous, session.open_at, config.annual_cash_yield)
            cash += cash_yield
            corp = actions.get(session.open_at, {})
            ratio = corp.get("split_ratio", ONE)
            shares *= ratio
            dividend = shares * corp.get("cash_dividend_per_share", ZERO)
            cash += dividend
            intent = scheduled.get(session.open_at)
            fill = None
            if intent is not None:
                cash, shares, fill = _trade(intent, quote, cash, shares, config)
                status[indices[id(intent)]] = "filled" if fill else "no_trade"
                if fill:
                    fills.append(fill)
            additional_yield = _accrue(cash, session.open_at, session.close_at,
                                       config.annual_cash_yield)
            cash += additional_yield
            cash_yield += additional_yield
            equity = cash + shares * mark.price
            if equity <= ZERO or cash < ZERO or shares < ZERO:
                raise AccountingError("Invalid ledger equity, cash or position")
            exposure = shares * mark.price / equity
            for name, value in (("equity", equity), ("cash", cash), ("quantity", shares),
                                ("cash yield", cash_yield), ("dividend", dividend),
                                ("turnover", fill.turnover if fill else ZERO),
                                ("fees", fill.fee if fill else ZERO),
                                ("slippage", fill.slippage if fill else ZERO)):
                _number(value, name)
            ledger.append(LedgerPoint(session.close_at, mark.available_at, cash, shares,
                                      mark.price, equity, exposure, fill.turnover if fill else ZERO,
                                      fill.fee if fill else ZERO, fill.slippage if fill else ZERO,
                                      dividend, cash_yield, ratio))
            previous = session.close_at
    dispositions = tuple(IntentDisposition(intent, status[i]) for i, intent in enumerate(intents))
    return AccountingResult(config, tuple(fills), tuple(ledger), dispositions)
