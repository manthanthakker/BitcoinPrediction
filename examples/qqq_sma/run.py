"""Run the offline reference: PYTHONPATH=src python -m examples.qqq_sma.run --output-dir out

All prices, quotes, dates and returns in this fixture are synthetic. This is
neither historical QQQ performance nor an investment recommendation.
"""

import argparse
import csv
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from zoneinfo import ZoneInfo

from finthesis.components.datasets.local import FileBars, SessionCalendar
from finthesis.components.evaluators import PortfolioScores
from finthesis.components.features import SMA
from finthesis.components.strategies import BuyAndHold, Cash, SMALongCash
from finthesis.core.catalog import builtin_registry
from finthesis.core.research_spec import (
    BacktestPlan, BenchmarkPlan, Budget, ComponentRef, DataPlan, ResearchSpec, TimeRange,
)
from finthesis.core.validation import validate
from finthesis.engine.backtest.accounting import AccountingConfig, CloseMark, OpenQuote
from finthesis.engine.backtest.metrics import Annualization, PortfolioBenchmark, run_portfolio_benchmark, valuation_sessions
from finthesis.engine.backtest.replay import ReplayConfig, TradingSession

ASSET = "QQQ-SYNTHETIC"
CALENDAR = "synthetic-us-equity"
VERSION = "0.1.0"
SOURCE_REVISION = "qqq-synthetic-sma150-v1"
WINDOW = 150
DELAY = timedelta(minutes=1)
NY = ZoneInfo("America/New_York")
UTC = timezone.utc
# Explicit illustrative session exclusions, not an authoritative exchange schedule.
HOLIDAYS = frozenset(date.fromisoformat(day) for day in (
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29",
    "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
))
EARLY_CLOSE = date(2024, 7, 3)


@dataclass(frozen=True)
class ReferenceFixture:
    sessions: tuple[TradingSession, ...]
    bars: tuple[Mapping[str, object], ...]
    opens: tuple[OpenQuote, ...]
    marks: tuple[CloseMark, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bars", tuple(MappingProxyType(dict(row)) for row in self.bars))


@dataclass(frozen=True)
class ReferencePolicy:
    """Pinned execution-policy supplement until ResearchSpec owns these fields."""

    replay: ReplayConfig
    accounting: AccountingConfig
    annualization: Annualization
    schema_version: int = 1


def _timestamp(day: date, clock: time) -> datetime:
    return datetime.combine(day, clock, NY).astimezone(UTC)


def _close(index: int) -> int:
    if index < 149:
        return 100
    if index == 149:
        return 110
    if index < 155:
        return 120
    if index == 155:
        return 100
    if index < 164:
        return 90
    if index == 164:
        return 130  # Terminal rebound signal cannot trade on the partial session.
    return 10  # Deliberately unavailable future close, outside valuation cutoff.


def generate_fixture() -> ReferenceFixture:
    """Generate synthetic bars and independent at-open/close evidence."""
    sessions, bars, opens, marks = [], [], [], []
    day = date(2024, 1, 2)
    previous_close = 100
    while len(sessions) < 166:
        if day.weekday() < 5 and day not in HOLIDAYS:
            index = len(sessions)
            session = TradingSession(_timestamp(day, time(9, 30)),
                                     _timestamp(day, time(13 if day == EARLY_CLOSE else 16)))
            close = _close(index)
            opening = previous_close
            available = session.close_at + DELAY
            sessions.append(session)
            # Synthetic open is a separate fixture event, attested at its open;
            # it is NOT inferred from a historical daily bar's publication.
            opens.append(OpenQuote(ASSET, session.open_at, session.open_at, opening))
            marks.append(CloseMark(ASSET, session.close_at, available, close))
            bars.append({
                "asset": ASSET, "observed_at": session.close_at, "available_at": available,
                "open": opening, "high": max(opening, close) + 1,
                "low": min(opening, close) - 1, "close": close, "volume": 10000 + index,
            })
            previous_close = close
        day += timedelta(days=1)
    return ReferenceFixture(tuple(sessions), tuple(bars), tuple(opens), tuple(marks))


def _plain(value):
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, timedelta):
        return {"seconds": value.total_seconds()}
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _canonical(value) -> str:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


def _csv(records) -> str:
    rows = tuple(_plain(row) for row in records)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def make_policy(fixture: ReferenceFixture) -> ReferencePolicy:
    sessions = fixture.sessions
    # Include only full-session closes; the next open is before end but its
    # close is later. F03.1 must not schedule a terminal fill into that session.
    cutoff = sessions[-1].open_at + timedelta(hours=1)
    replay = ReplayConfig((ASSET,), CALENDAR, sessions[0].close_at, sessions[149].close_at,
                          cutoff, cutoff, sessions, decision_delay=DELAY)
    accounting = AccountingConfig(ASSET, cutoff, 10000, "USD", 10, 5,
                                  price_tick="0.01", quantity_lot=1,
                                  annual_cash_yield=0, corporate_action_policy="none")
    annualization = Annualization(CALENDAR, 252, year_days=365.2425, annual_risk_free_rate=0)
    return ReferencePolicy(replay, accounting, annualization)


def make_spec(policy: ReferencePolicy, calendar: SessionCalendar) -> ResearchSpec:
    """Metadata-only validated benchmark; logical fixture paths are relative."""
    replay, account = policy.replay, policy.accounting

    def ref(kind, identifier, parameters=None):
        return ComponentRef(kind, identifier, VERSION, parameters or {})

    dataset = ref("dataset", "finthesis/local-bars", {
        "path": "bars.csv", "source_revision": SOURCE_REVISION, "license": "MIT",
        "volume_unit": "synthetic shares", "price_unit": "USD/share", "calendar": _plain(calendar),
    })
    evaluator = ref("evaluator", "reference/portfolio-scores",
                    {"period": "synthetic exchange session", "currency": account.currency})
    sma = ref("feature", "technical/sma", {"window": WINDOW})
    child_budget = Budget(60, 1, 0, False)

    def arm(strategy, features, parameters):
        data = DataPlan(dataset, TimeRange(replay.warmup_start, replay.end), replay.assets, features)
        plan = BacktestPlan(data, ref("strategy", strategy, parameters), (evaluator,),
                            float(account.initial_cash), account.currency,
                            float(account.fee_bps), float(account.slippage_bps))
        return ResearchSpec(replay.as_of, "America/New_York", CALENDAR, 42, child_budget, plan)

    candidate = arm("reference/sma-long-cash", (sma,), {"asset": ASSET, "window": WINDOW, "threshold": 0})
    buy_hold = arm("reference/buy-and-hold", (), {"asset": ASSET})
    cash = arm("reference/cash", (), {"asset": ASSET})
    spec = ResearchSpec(replay.as_of, "America/New_York", CALENDAR, 42, Budget(180, 1, 0, False),
                        BenchmarkPlan((candidate, buy_hold, cash), buy_hold.fingerprint()))
    validated = validate(spec, builtin_registry())
    if not validated.valid:
        raise ValueError(f"Reference spec failed metadata validation: {validated.issues}")
    return validated.spec


def _arms(result: PortfolioBenchmark):
    return (("SMA 150", result.candidate), ("Buy and hold", result.buy_and_hold), ("Cash", result.cash))


def _drawdowns(equities):
    peak = equities[0]
    result = []
    for equity in equities:
        peak = max(peak, equity)
        result.append(1 - equity / peak)
    return result


def _chart(result: PortfolioBenchmark) -> str:
    """Deterministic two-panel SVG; all arms share exactly one date roster."""
    arms = _arms(result)
    equity = [[float(point.equity) for point in arm.accounting.ledger] for _, arm in arms]
    drawdowns = [_drawdowns(values) for values in equity]
    count = len(equity[0])
    left, right = 90, 970
    colors = ("#167D85", "#3556A8", "#687385")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="650" viewBox="0 0 1000 650">',
        '<rect width="1000" height="650" fill="#f7f9fc"/>',
        '<g font-family="Arial, sans-serif" fill="#18263c">',
        '<text x="40" y="42" font-size="25" font-weight="bold">Synthetic QQQ-like 150-session SMA</text>',
        '<text x="40" y="68" font-size="15">Illustrative simulation only • synthetic prices, not historical QQQ returns</text>',
    ]
    for index, (label, _) in enumerate(arms):
        x = 40 + index * 235
        lines.extend((f'<line x1="{x}" y1="94" x2="{x+28}" y2="94" stroke="{colors[index]}" stroke-width="4"/>',
                      f'<text x="{x+36}" y="99" font-size="15">{label}</text>'))

    def panel(series, top, bottom, title, lower, upper, formatter):
        lines.append(f'<text x="40" y="{top-12}" font-size="17" font-weight="bold">{title}</text>')
        for i in range(5):
            y = top + (bottom-top)*i/4
            value = upper-(upper-lower)*i/4
            lines.extend((f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#d7dfeb"/>',
                          f'<text x="{left-9}" y="{y+5:.2f}" font-size="12" text-anchor="end">{formatter(value)}</text>'))
        for values, color in zip(series, colors):
            coords = " ".join(f"{left+(right-left)*i/(count-1):.2f},{top+(upper-value)/(upper-lower)*(bottom-top):.2f}"
                              for i, value in enumerate(values))
            lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.8"/>')

    minimum = min(min(values) for values in equity)
    maximum = max(max(values) for values in equity)
    cushion = max((maximum-minimum)*.08, 1)
    panel(equity, 145, 340, "Net equity (USD)", minimum-cushion, maximum+cushion, lambda v: f"${v:,.0f}")
    panel(drawdowns, 402, 575, "Drawdown (positive loss from peak)", 0,
          max(max(values) for values in drawdowns)*1.08 or 0.01, lambda v: f"{v:.0%}")
    ledger = result.candidate.accounting.ledger
    lines.extend((f'<text x="{left}" y="602" font-size="13">{ledger[0].at.date()}</text>',
                  f'<text x="{right}" y="602" font-size="13" text-anchor="end">{ledger[-1].at.date()}</text>',
                  '<text x="40" y="635" font-size="13">Matched sessions • next eligible open • explicit fees and slippage • no partial-session fills</text>',
                  '</g></svg>'))
    return "\n".join(lines) + "\n"


def run_reference(output_dir: Path) -> PortfolioBenchmark:
    """Write deterministic evidence and return the real engine results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Reference output directory must be empty")
    fixture = generate_fixture()
    policy = make_policy(fixture)
    replay, account = policy.replay, policy.accounting
    calendar = SessionCalendar(CALENDAR, fixture.sessions[0].open_at,
                               fixture.sessions[-1].close_at + DELAY + timedelta(seconds=1),
                               tuple(session.close_at for session in fixture.sessions), DELAY)
    spec = make_spec(policy, calendar)
    bars_csv = _csv(fixture.bars)
    open_csv, mark_csv = _csv(fixture.opens), _csv(fixture.marks)
    (output_dir / "bars.csv").write_text(bars_csv, encoding="utf-8", newline="")
    (output_dir / "opens.csv").write_text(open_csv, encoding="utf-8", newline="")
    (output_dir / "marks.csv").write_text(mark_csv, encoding="utf-8", newline="")
    provider = FileBars(output_dir / "bars.csv", source_revision=SOURCE_REVISION, license="MIT",
                        volume_unit="synthetic shares", price_unit="USD/share", calendar=calendar)
    complete = valuation_sessions(replay)
    open_times, close_times = {s.open_at for s in complete}, {s.close_at for s in complete}
    result = run_portfolio_benchmark(
        provider, (SMA(WINDOW),), SMALongCash(ASSET, window=WINDOW), Cash(ASSET), BuyAndHold(ASSET),
        replay, account, tuple(item for item in fixture.opens if item.at in open_times),
        tuple(item for item in fixture.marks if item.at in close_times), policy.annualization,
        PortfolioScores("synthetic exchange session", account.currency),
    )
    spec_json = spec.canonical_json()
    policy_json = _canonical(policy)
    (output_dir / "research_spec.json").write_text(spec_json + "\n", encoding="utf-8")
    (output_dir / "execution_policy.json").write_text(policy_json + "\n", encoding="utf-8")
    hashes = {"research_spec": spec.fingerprint(), "execution_policy": _hash(policy_json),
              "bars.csv": _hash(bars_csv), "opens.csv": _hash(open_csv), "marks.csv": _hash(mark_csv)}
    report = {
        "data_status": "synthetic_only_not_historical_qqq",
        "historical_qqq_status": "not_run_unverified_data_license_and_authorization",
        "annualized_metrics_note": "Illustrative short synthetic sample, not evidence of long-term performance.",
        "source_revision": SOURCE_REVISION,
        "hashes": hashes,
        "experiment_fingerprint": _hash(_canonical(hashes)),
        "valuation_periods": len(complete),
        "warmup_sessions": WINDOW - 1,
        "partial_session_excluded": _plain(fixture.sessions[-1]),
        "arms": {},
    }
    ledger_rows, fill_rows, comparison_rows = [], [], []
    for label, arm in _arms(result):
        report["arms"][label] = {
            "metrics": dict(arm.report.metrics), "flags": arm.report.flags,
            "fill_count": len(arm.accounting.fills),
            "terminal_intents": sum(d.status == "terminal" for d in arm.accounting.dispositions),
        }
        comparison_rows.append({"strategy": label, **arm.report.metrics})
        for point, drawdown in zip(arm.accounting.ledger, _drawdowns([float(p.equity) for p in arm.accounting.ledger])):
            ledger_rows.append({"strategy": label, **_plain(point), "drawdown": drawdown})
        for fill in arm.accounting.fills:
            fill_rows.append({"strategy": label, **_plain(fill)})
    (output_dir / "comparison.json").write_text(_canonical(report) + "\n", encoding="utf-8")
    (output_dir / "comparison.csv").write_text(_csv(comparison_rows), encoding="utf-8", newline="")
    (output_dir / "ledger.csv").write_text(_csv(ledger_rows), encoding="utf-8", newline="")
    (output_dir / "fills.csv").write_text(_csv(fill_rows), encoding="utf-8", newline="")
    (output_dir / "equity_drawdown.svg").write_text(_chart(result), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty output directory")
    args = parser.parse_args()
    result = run_reference(args.output_dir)
    print("Synthetic QQQ-like fixture only (not historical QQQ performance)")
    for label, arm in _arms(result):
        print(f"{label:>12}: {arm.accounting.ledger[-1].equity} USD")
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
