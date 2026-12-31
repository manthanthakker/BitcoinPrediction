"""Calendar-declared, net-equity portfolio metrics and matched reference arms.

Accounting costs are already reflected in net equity; this layer reports them,
never subtracts them again. Annualized volatility and Sharpe use the explicitly
declared periods per year, while CAGR uses actual elapsed UTC time and the
declared year length. Exposure is the arithmetic mean of close-mark invested
notional/equity, excluding the initial cash baseline; turnover is the sum of
execution notional/pre-trade equity as recorded by accounting.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from math import expm1, fsum, isclose, isfinite, log1p, sqrt
from numbers import Real
from statistics import fmean, stdev
from types import MappingProxyType
from typing import Iterable, Mapping

from ...core.contracts import DatasetProvider, EvaluationContext, Evaluator, Feature, MetricResult, Strategy
from .accounting import (
    AccountingConfig, AccountingResult, CloseMark, CorporateAction, OpenQuote, simulate_accounting,
)
from .replay import ReplayConfig, TradingSession, replay


def _finite(value, name: str) -> float:
    try:
        if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
            raise ValueError
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class Annualization:
    """Explicit calendar conventions; no guessed equities/crypto defaults."""

    calendar: str
    periods_per_year: float
    year_days: float = 365.2425
    annual_risk_free_rate: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.calendar, str) or not self.calendar.strip():
            raise ValueError("Explicit calendar ID required")
        for name in ("periods_per_year", "year_days", "annual_risk_free_rate"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.periods_per_year <= 0 or self.year_days <= 0 or self.annual_risk_free_rate <= -1:
            raise ValueError("Invalid annualization or effective annual risk-free rate")


@dataclass(frozen=True)
class PortfolioReport:
    annualization: Annualization
    currency: str
    expected_periods: int
    observed_periods: int
    missing_periods: tuple[datetime, ...]
    metrics: Mapping[str, float | None]
    additional_metrics: Mapping[str, float]
    flags: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "missing_periods", tuple(self.missing_periods))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "additional_metrics", MappingProxyType(dict(self.additional_metrics)))
        object.__setattr__(self, "flags", tuple(self.flags))

    @property
    def complete(self) -> bool:
        return not self.missing_periods and self.expected_periods == self.observed_periods


_NAMES = ("total_return", "period_volatility", "annualized_volatility", "cagr", "sharpe",
          "max_drawdown", "mean_close_exposure", "turnover", "fees", "slippage", "costs",
          "dividend_income", "cash_yield")
_REFERENCE = frozenset(("total_return", "volatility", "max_drawdown", "turnover", "costs"))


def _sessions(sessions: Iterable[TradingSession]) -> tuple[TradingSession, ...]:
    result = tuple(sessions)
    if not result or any(not isinstance(s, TradingSession) for s in result):
        raise ValueError("Expected explicit nonempty valuation session roster")
    if any(a.close_at > b.open_at for a, b in zip(result, result[1:])):
        raise ValueError("Valuation sessions must be chronological and nonoverlapping")
    return result


def _validate_ledger(accounting: AccountingResult, sessions: tuple[TradingSession, ...]) -> tuple[datetime, ...]:
    ledger = accounting.ledger
    if not ledger or ledger[0].at != sessions[0].open_at:
        raise ValueError("Missing pre-trading baseline at first session open")
    baseline = ledger[0]
    if (baseline.available_at != baseline.at or baseline.equity != accounting.config.initial_cash
            or baseline.cash != baseline.equity or baseline.quantity != 0 or baseline.mark_price is not None
            or any(getattr(baseline, name) != 0 for name in (
                "exposure", "turnover", "fees", "slippage", "dividend_income", "cash_yield"))
            or baseline.split_ratio != 1):
        raise ValueError("Invalid pre-trading cash baseline")
    if any(a.at >= b.at for a, b in zip(ledger, ledger[1:])):
        raise ValueError("Ledger timestamps must be strictly increasing")
    expected = {session.close_at for session in sessions}
    observed = {point.at for point in ledger[1:]}
    if observed - expected:
        raise ValueError("Ledger contains off-calendar close marks")
    if sessions[-1].close_at > accounting.config.as_of:
        raise ValueError("Valuation roster exceeds accounting cutoff")
    for point in ledger:
        if point.at > point.available_at or point.available_at > accounting.config.as_of:
            raise ValueError("Ledger point is not settled at accounting cutoff")
        for name in ("equity", "cash", "quantity", "exposure", "turnover", "fees", "slippage",
                     "dividend_income", "cash_yield"):
            value = _finite(getattr(point, name), name)
            if value < 0 or (name == "equity" and value <= 0) or (name == "exposure" and value > 1):
                raise ValueError(f"Invalid ledger {name}")
        if point is not baseline and (point.mark_price is None or _finite(point.mark_price,"mark price") <= 0):
            raise ValueError("Close mark price must be positive")
    return tuple(sorted(expected - observed))


def _plugin_values(evaluator: Evaluator, context: EvaluationContext) -> dict[str, float]:
    result = evaluator.evaluate(context)
    if not isinstance(result, MetricResult):
        raise ValueError("Expected MetricResult from portfolio evaluator")
    if any(not isinstance(name, str) or not name.strip() for name in result.values):
        raise ValueError("Invalid evaluator metric name")
    return {name: _finite(value, name) for name, value in result.values.items()}


def evaluate_portfolio(accounting: AccountingResult, sessions: Iterable[TradingSession],
                       annualization: Annualization, reference_evaluator: Evaluator,
                       *, additional_evaluators: Iterable[Evaluator] = ()) -> PortfolioReport:
    """Evaluate settled equity using the reference PortfolioScores contract.

    The caller injects the reviewed reference evaluator (required outputs:
    total_return, per-period sample volatility, positive max_drawdown, turnover,
    and costs). Other evaluators may be plugged in without engine edits.
    Incomplete ledgers return explicit missing periods and no comparison
    metrics; do not annualize an incomplete path or fill data gaps.
    """
    sessions = _sessions(sessions)
    if annualization.calendar == "utc_daily":
        day = timedelta(days=1)
        if (any(s.close_at-s.open_at != day or s.open_at.time() != datetime.min.time() for s in sessions)
                or any(a.close_at != b.open_at for a,b in zip(sessions,sessions[1:]))):
            raise ValueError("UTC daily valuation roster must contain consecutive full UTC days")
    missing = _validate_ledger(accounting, sessions)
    observed = len(accounting.ledger)-1
    values: dict[str, float | None] = dict.fromkeys(_NAMES)
    extra = {}
    flags = []
    if missing:
        flags.append("incomplete_periods")
        return PortfolioReport(annualization, accounting.config.currency, len(sessions), observed,
                               missing, values, extra, tuple(flags))
    points = accounting.equity_points()
    returns = [right.equity / left.equity - 1 for left, right in zip(points, points[1:])]
    if not all(isfinite(value) for value in returns):
        raise ValueError("Nonfinite period return")
    ledger = accounting.ledger[1:]
    values.update(total_return=points[-1].equity / points[0].equity - 1,
                  mean_close_exposure=fmean(float(point.exposure) for point in ledger),
                  turnover=fsum(point.turnover for point in points),
                  fees=fsum(float(point.fees) for point in ledger),
                  slippage=fsum(float(point.slippage) for point in ledger),
                  costs=fsum(point.costs for point in points),
                  dividend_income=fsum(float(point.dividend_income) for point in ledger),
                  cash_yield=fsum(float(point.cash_yield) for point in ledger))
    if observed >= 2:
        context = EvaluationContext(accounting.config.as_of, equity=points)
        metadata = getattr(reference_evaluator, "metadata", None)
        parameters = dict(getattr(metadata, "parameters", ()))
        if "currency" in parameters and parameters["currency"] != accounting.config.currency:
            raise ValueError("Reference evaluator currency mismatch")
        reference = _plugin_values(reference_evaluator, context)
        if set(reference) != _REFERENCE:
            raise ValueError("Reference portfolio evaluator output schema mismatch")
        # The reference evaluator is intentionally injected, not hardwired.
        # Accounting totals are authoritative; reject inconsistent output
        # rather than compare an evaluator that double-counts costs.
        for name in ("total_return", "turnover", "costs"):
            if not isclose(reference[name], values[name], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Reference evaluator disagrees with net ledger {name}")
        volatility = reference["volatility"]
        drawdown = reference["max_drawdown"]
        if volatility < 0 or not 0 <= drawdown <= 1:
            raise ValueError("Reference evaluator produced invalid risk metrics")
        peak = points[0].equity
        expected_drawdown = 0.0
        for point in points:
            peak = max(peak, point.equity)
            expected_drawdown = max(expected_drawdown, 1-point.equity/peak)
        if (not isclose(volatility, stdev(returns), rel_tol=1e-12, abs_tol=0)
                or not isclose(drawdown, expected_drawdown, rel_tol=1e-12, abs_tol=0)):
            raise ValueError("Reference evaluator disagrees with ledger risk conventions")
        values["period_volatility"] = volatility
        values["annualized_volatility"] = volatility * sqrt(annualization.periods_per_year)
        values["max_drawdown"] = drawdown
        if volatility == 0:
            flags.append("sharpe_undefined_zero_volatility")
        else:
            try:
                risk_free = expm1(log1p(annualization.annual_risk_free_rate)
                                  / annualization.periods_per_year)
                sharpe = (fmean(returns)-risk_free)/volatility * sqrt(annualization.periods_per_year)
                values["sharpe"] = _finite(sharpe,"Sharpe")
            except (ValueError, OverflowError, ZeroDivisionError):
                flags.append("sharpe_not_representable")
        for evaluator in additional_evaluators:
            result = _plugin_values(evaluator, context)
            if result.keys() & (values.keys() | extra.keys() | _REFERENCE):
                raise ValueError("Duplicate portfolio metric name")
            extra.update(result)
    else:
        flags.append("insufficient_periods_for_sample_risk")
        values["max_drawdown"] = max(0.0, 1-points[-1].equity/points[0].equity)
        if tuple(additional_evaluators):
            flags.append("additional_evaluators_not_run_insufficient_periods")
    elapsed = (points[-1].at - points[0].at).total_seconds()
    try:
        # log1p/expm1 avoid losing small net changes in annualization.
        values["cagr"] = _finite(expm1(log1p(values["total_return"])
                                     * annualization.year_days * 86400 / elapsed), "CAGR")
    except (ValueError, OverflowError, ZeroDivisionError):
        flags.append("cagr_not_representable")
    for name, value in values.items():
        if value is not None and not isfinite(value):
            values[name] = None
            flags.append(f"{name}_not_representable")
    return PortfolioReport(annualization, accounting.config.currency, len(sessions), observed,
                           (), values, extra, tuple(flags))


@dataclass(frozen=True)
class BenchmarkArm:
    accounting: AccountingResult
    report: PortfolioReport


@dataclass(frozen=True)
class PortfolioBenchmark:
    candidate: BenchmarkArm
    cash: BenchmarkArm
    buy_and_hold: BenchmarkArm


class _SnapshotCache:
    """Use identical immutable per-origin snapshots in all benchmark arms."""

    def __init__(self, provider: DatasetProvider):
        self.provider = provider
        self.cache = {}

    def snapshot(self, request):
        if request not in self.cache:
            self.cache[request] = self.provider.snapshot(request)
        return self.cache[request]


def valuation_sessions(config: ReplayConfig) -> tuple[TradingSession, ...]:
    """The exact full-period close roster [start, end); no partial last session."""
    return _sessions(s for s in config.sessions if config.start <= s.close_at < config.end)


def run_portfolio_benchmark(provider: DatasetProvider, features: Iterable[Feature],
                            strategy: Strategy, cash_strategy: Strategy, buy_hold_strategy: Strategy,
                            replay_config: ReplayConfig, accounting_config: AccountingConfig,
                            opens: Iterable[OpenQuote], marks: Iterable[CloseMark],
                            annualization: Annualization, reference_evaluator: Evaluator,
                            *, corporate_actions: Iterable[CorporateAction] = (),
                            additional_evaluators: Iterable[Evaluator] = ()) -> PortfolioBenchmark:
    """Run candidate, cash and fully invested target on identical assumptions.

    The caller supplies independent executable-open quote and settled close-mark
    evidence; this function never fabricates open availability from daily bars.
    Reference buy-and-hold targets full investment each opportunity, including
    reinvestment subject to lots, transaction costs, and corporate-action policy.
    """
    if replay_config.assets != (accounting_config.asset,) or replay_config.as_of != accounting_config.as_of:
        raise ValueError("Benchmark requires matching single-asset scope and cutoff")
    if annualization.calendar != replay_config.calendar:
        raise ValueError("Annualization calendar mismatch")
    sessions = valuation_sessions(replay_config)
    opens, marks = tuple(opens), tuple(marks)
    actions = tuple(corporate_actions)
    extra = tuple(additional_evaluators)
    provider = _SnapshotCache(provider)
    expected_decisions = tuple(s.close_at+replay_config.decision_delay for s in sessions
                               if s.close_at+replay_config.decision_delay < replay_config.end)

    def arm(component: Strategy, plugins: tuple[Feature, ...], expected_weight: float | None = None):
        intents = replay(provider, plugins, component, replay_config)
        if expected_weight is not None and (
            tuple(intent.signal.decision_at for intent in intents) != expected_decisions
            or any(intent.signal.target_weight != expected_weight for intent in intents)
        ):
            raise ValueError("Reference strategy returned unexpected decision cohort or allocation")
        result = simulate_accounting(sessions,intents,opens,marks,accounting_config,
                                     corporate_actions=actions)
        report = evaluate_portfolio(result,sessions,annualization,reference_evaluator,
                                    additional_evaluators=extra)
        if not report.complete:
            raise ValueError("Matched comparison requires complete valuation periods")
        return BenchmarkArm(result,report)

    return PortfolioBenchmark(arm(strategy,tuple(features)), arm(cash_strategy,(),0.0),
                              arm(buy_hold_strategy,(),1.0))
