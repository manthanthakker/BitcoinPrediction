"""Historical market replay with explicit decision and execution instants.

No fills, prices at future opens, portfolio state, or order execution live here.
A provider is queried afresh at each decision, not once at the end of history.
The next eligible open must be strictly later than the decision. In a continuous
UTC daily market, a close and the adjacent open share a timestamp; the coincident
open cannot be assumed tradable after observing the close, so it is excluded.

Schedules describe trading opportunities, not evidence of executable prices.
Exchange schedules must be supplied explicitly and independently of market bars.
"""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import fsum, isfinite
from typing import Iterable

from ..pit import compose_features, fetch_snapshot

from ...core.contracts import (
    DataRequest, DatasetProvider, DecisionContext, Feature, FeatureBatch,
    Observation, Signal, Strategy,
)

UTC_DAILY = "utc_daily"
DAY = timedelta(days=1)


def _instant(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Expected timezone-aware timestamp")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class TradingSession:
    """One session with explicit tradable open and observed bar close."""

    open_at: datetime
    close_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "open_at", _instant(self.open_at))
        object.__setattr__(self, "close_at", _instant(self.close_at))
        if self.open_at >= self.close_at:
            raise ValueError("Trading session open must precede close")


def utc_daily_sessions(start: datetime, end: datetime) -> tuple[TradingSession, ...]:
    """Canonical continuous sessions covering close labels and subsequent opens.

    Include sessions whose close is >= start and whose open is < end for
    calendar coverage. Replay only schedules fills on complete sessions whose
    close is in the research interval [start, end).
    """
    start, end = _instant(start), _instant(end)
    if start >= end:
        raise ValueError("Expected start < end")
    close = start.replace(hour=0, minute=0, second=0, microsecond=0)
    if close < start:
        close += DAY
    sessions = []
    while close - DAY < end:
        sessions.append(TradingSession(close - DAY, close))
        close += DAY
    return tuple(sessions)


@dataclass(frozen=True)
class ReplayConfig:
    """Replay research decisions in [start, end), with prior data for warm-up.

    Decision time is close + declared delay, not the retrospective observation
    delivery timestamp. No decision or scheduled fill after end is allowed.
    as_of must cover the entire research interval; it is not passed to plugins
    as the per-origin cutoff.
    """

    assets: tuple[str, ...]
    calendar: str
    warmup_start: datetime
    start: datetime
    end: datetime
    as_of: datetime
    sessions: tuple[TradingSession, ...]
    decision_delay: timedelta = timedelta(0)

    def __post_init__(self) -> None:
        for name in ("warmup_start", "start", "end", "as_of"):
            object.__setattr__(self, name, _instant(getattr(self, name)))
        assets = tuple(self.assets)
        if (isinstance(self.assets, str) or not assets
                or any(not isinstance(asset, str) or not asset.strip() for asset in assets)
                or len(set(assets)) != len(assets)):
            raise ValueError("Expected unique nonempty requested assets")
        if not isinstance(self.calendar, str) or not self.calendar.strip():
            raise ValueError("Explicit calendar required")
        if not self.warmup_start <= self.start < self.end <= self.as_of:
            raise ValueError("Expected warmup_start <= start < end <= as_of")
        if not isinstance(self.decision_delay, timedelta) or self.decision_delay < timedelta(0):
            raise ValueError("Decision delay must be nonnegative")
        sessions = tuple(self.sessions)
        if not sessions or any(not isinstance(session, TradingSession) for session in sessions):
            raise ValueError("Explicit TradingSession sequence required")
        for previous, current in zip(sessions, sessions[1:]):
            if previous.close_at > current.open_at:
                raise ValueError("Trading sessions must be chronological and nonoverlapping")
        if self.calendar == UTC_DAILY:
            expected = utc_daily_sessions(self.warmup_start, self.end)
            if sessions != expected:
                raise ValueError("UTC daily schedule must cover each calendar day without gaps")
        for i, session in enumerate(sessions[:-1]):
            if self.start <= session.close_at < self.end:
                if session.close_at + self.decision_delay >= sessions[i+1].close_at:
                    raise ValueError("Decision delay crosses the next session close")
        object.__setattr__(self, "assets", tuple(sorted(assets)))
        object.__setattr__(self, "sessions", sessions)


def _weight(value: float) -> float:
    try:
        valid = type(value) in (int, float) and isfinite(value) and 0 <= value <= 1
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Replay supports finite long/cash target weights in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class ScheduledIntent:
    """Signal plus eligible future open instant, or None for terminal intent.

    This is not a fill, order or guarantee that market evidence exists.
    """

    signal: Signal
    execution_at: datetime | None

    def __post_init__(self) -> None:
        if not isinstance(self.signal, Signal) or not isinstance(self.signal.asset, str) or not self.signal.asset.strip():
            raise ValueError("Expected valid Signal")
        _weight(self.signal.target_weight)
        if self.execution_at is not None:
            execution = _instant(self.execution_at)
            if execution <= self.signal.decision_at:
                raise ValueError("Execution must be strictly later than decision")
            object.__setattr__(self, "execution_at", execution)


class ReplayDataError(ValueError):
    """Point-in-time evidence cannot support the requested replay decision."""


def _raw_snapshot(provider: DatasetProvider, request: DataRequest,
                  closes: tuple[datetime, ...]) -> dict[tuple[str, datetime], Observation]:
    return fetch_snapshot(provider, request, closes, error_type=ReplayDataError)[1]


def _compute_features(rows: dict[tuple[str, datetime], Observation],
                      features: tuple[Feature, ...], decision: datetime) -> FeatureBatch:
    return compose_features(rows, features, decision, error_type=ReplayDataError)


def replay_requests(config: ReplayConfig) -> tuple[tuple[DataRequest, tuple[datetime, ...]], ...]:
    """Exact causal requests shared by replay and explicit dataset binding."""
    closes = tuple(s.close_at for s in config.sessions if config.warmup_start <= s.close_at < config.end)
    requests = []
    for i, close in enumerate(closes):
        decision = close + config.decision_delay
        if close >= config.start and decision < config.end:
            requests.append((DataRequest(config.assets, config.warmup_start, close+timedelta(microseconds=1),
                                         decision, config.calendar), closes[:i+1]))
    return tuple(requests)


def replay(provider: DatasetProvider, features: Iterable[Feature], strategy: Strategy,
           config: ReplayConfig) -> tuple[ScheduledIntent, ...]:
    """Run chronological, no-fill long/cash replay against explicit sessions.

    Missing observations fail closed, never silently reuse stale prices. A
    provider and plugins receive only history at the current cutoff; arbitrary
    external plugin code remains outside the scope of this data-path guarantee.
    """
    features = tuple(features)
    # A fill must belong to a complete valuation session. An open before
    # end with a close at/after end cannot be settled in this research
    # interval and is not a tradable opportunity for this replay.
    opens = tuple(s.open_at for s in config.sessions if config.start <= s.close_at < config.end)
    intents = []
    for request, closes in replay_requests(config):
        decision = request.as_of
        rows = _raw_snapshot(provider, request, closes)
        batch = _compute_features(rows, features, decision)
        signals = strategy.signal(DecisionContext(decision, batch))
        if not isinstance(signals, tuple):
            raise ValueError("Expected tuple of strategy signals")
        assets = set()
        weights = []
        for signal in signals:
            if not isinstance(signal, Signal) or signal.asset not in config.assets:
                raise ValueError("Strategy emitted signal for unknown asset")
            if signal.asset in assets or signal.decision_at != decision:
                raise ValueError("Duplicate asset signal or incorrect decision timestamp")
            assets.add(signal.asset)
            weights.append(_weight(signal.target_weight))
        if fsum(weights) > 1:
            raise ValueError("Combined target weights exceed unlevered portfolio exposure")
        next_index = bisect_right(opens, decision)
        execution = opens[next_index] if next_index < len(opens) else None
        for signal in sorted(signals, key=lambda signal: signal.asset):
            intents.append(ScheduledIntent(signal, execution))
    return tuple(intents)
