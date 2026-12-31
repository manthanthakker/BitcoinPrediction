"""Shared close-to-close horizon and label construction for task plugins.

Origins use the availability of the opening observation rather than assuming
prices are known instantaneously. Only settled observations enter label
construction. Callers supply actual exchange close instants (including
holidays and early closes); a missing bar is never replaced by a later bar.
"""

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite
from numbers import Real
from typing import Callable, Iterable

from ...core.contracts import Observation, SettledLabel, TaskRequest
from ...core.label_contracts import SessionSchedule

UTC_DAILY = "utc_daily"


def _utc(instant: datetime) -> datetime:
    if instant.utcoffset() is None:
        raise ValueError("Expected timezone-aware timestamp")
    return instant.astimezone(timezone.utc)


@dataclass(frozen=True)
class SessionCalendar:
    """Explicit ordered schedule over the requested research interval.

    The caller is responsible for providing a complete exchange schedule,
    independent of which market observations happen to be present.
    """

    id: str
    closes: tuple[datetime, ...]

    def __post_init__(self) -> None:
        if not self.id or self.id == UTC_DAILY:
            raise ValueError("Expected an explicit non-UTC-daily calendar ID")
        closes = tuple(_utc(close) for close in self.closes)
        if not closes or any(left >= right for left, right in zip(closes, closes[1:])):
            raise ValueError("Session closes must be nonempty, unique and strictly increasing")
        object.__setattr__(self, "closes", closes)


def validate_request(request: TaskRequest, target: str) -> None:
    if request.target != target:
        raise ValueError(f"Expected target {target!r}")
    if isinstance(request.horizon, bool) or not isinstance(request.horizon, int) or request.horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if request.horizon_unit == "utc_day":
        if request.calendar != UTC_DAILY:
            raise ValueError("utc_day requires the utc_daily calendar")
    elif request.horizon_unit == "session":
        if not request.calendar or request.calendar == UTC_DAILY:
            raise ValueError("session requires an explicit exchange calendar")
    else:
        raise ValueError("Unknown horizon unit")


def _validated_closes(request: TaskRequest, calendar: SessionSchedule | None) -> tuple[datetime, ...]:
    if request.horizon_unit == "session":
        if calendar is None or calendar.id != request.calendar:
            raise ValueError("Session calendar does not match requested calendar")
        return SessionCalendar(calendar.id, calendar.closes).closes
    elif calendar is not None:
        raise ValueError("UTC-day horizons do not accept exchange sessions")
    return ()


def target_end(
    request: TaskRequest,
    origin_close: datetime,
    calendar: SessionSchedule | None = None,
) -> datetime | None:
    """Resolve the future close without reading future prices.

    A forecast origin close is the observation timestamp, not its delivery
    timestamp. An exhausted explicit schedule has no known target (None).
    """

    validate_request(request, request.target)
    closes = _validated_closes(request, calendar)
    return _resolve_target_end(request, _utc(origin_close), closes)


def _resolve_target_end(
    request: TaskRequest, origin_close: datetime, closes: tuple[datetime, ...],
) -> datetime | None:
    if request.horizon_unit == "utc_day":
        if origin_close != origin_close.replace(hour=0, minute=0, second=0, microsecond=0):
            raise ValueError("UTC daily bar close must be at UTC midnight")
        return origin_close + timedelta(days=request.horizon)
    index = bisect_left(closes, origin_close)
    if index == len(closes) or closes[index] != origin_close:
        raise ValueError("Origin close is absent from the supplied session calendar")
    end_index = index + request.horizon
    return closes[end_index] if end_index < len(closes) else None


def build_labels(
    request: TaskRequest,
    observations: Iterable[Observation],
    cutoff: datetime,
    transform: Callable[[float, float], float],
    *,
    calendar: SessionSchedule | None = None,
    price_field: str = "close",
) -> tuple[SettledLabel, ...]:
    """Construct only labels settled at cutoff, using exact horizon endpoints.

    A missing future close or one unavailable at cutoff yields no label. A
    delayed origin released on/after its target cannot support a forecast
    and is omitted. Duplicate visible closes or decision timestamps are
    rejected rather than silently selecting a price or collapsing labels.
    """

    cutoff = _utc(cutoff)
    validate_request(request, request.target)
    closes = _validated_closes(request, calendar)
    if not price_field:
        raise ValueError("price_field must be nonempty")
    indexed: dict[tuple[str, datetime], Observation] = {}
    for row in observations:
        if row.available_at > cutoff:
            continue
        key = (row.asset, row.observed_at)
        if not row.asset:
            raise ValueError("Observation asset must be nonempty")
        if key in indexed:
            raise ValueError("Duplicate visible asset/close observation")
        # Validate the actual close independently of whether a target exists.
        _resolve_target_end(request, row.observed_at, closes)
        price = row.values.get(price_field)
        if isinstance(price, bool) or not isinstance(price, Real) or not isfinite(price) or price <= 0:
            raise ValueError(f"Expected finite positive {price_field!r} price")
        indexed[key] = row

    result: list[SettledLabel] = []
    decisions: set[tuple[str, datetime]] = set()
    for row in indexed.values():
        end = _resolve_target_end(request, row.observed_at, closes)
        if end is None or end <= row.available_at:
            continue
        future = indexed.get((row.asset, end))
        if future is None:
            continue
        decision = (row.asset, row.available_at)
        if decision in decisions:
            raise ValueError("Ambiguous duplicate label decision timestamp")
        decisions.add(decision)
        result.append(SettledLabel(
            asset=row.asset,
            origin_at=row.available_at,
            target_end=end,
            settled_at=future.available_at,
            value=transform(float(row.values[price_field]), float(future.values[price_field])),
        ))
    return tuple(sorted(result, key=lambda label: (label.asset, label.origin_at)))
