"""Strict, offline daily OHLCV providers with explicit availability and provenance."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from ...core.contracts import (
    ComponentManifest, DataRequest, DatasetSnapshot, Observation, SnapshotMetadata,
)

FIELDS = ("open", "high", "low", "close", "volume")
UTC_DAILY = "utc_daily"
DAY = timedelta(days=1)
MANIFEST = ComponentManifest(
    id="finthesis/local-bars", family="dataset", version="0.1.0",
    description="Offline CSV/optional Parquet daily OHLCV; explicit calendar and availability",
    license="MIT", capabilities=("snapshot", "ohlcv"),
)


def instant(value: str | datetime) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Expected timezone-aware timestamp")
    return value.astimezone(timezone.utc)


def asset_key(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty asset symbol")
    return value.strip().upper()


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _validate_values(values: Mapping[str, float]) -> dict[str, float]:
    if set(values) != set(FIELDS):
        raise ValueError("Expected exactly open, high, low, close, volume")
    try:
        if any(isinstance(values[field], bool) for field in FIELDS):
            raise ValueError("Boolean OHLCV is not numeric market data")
        numbers = {field: float(values[field]) for field in FIELDS}
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Invalid OHLCV numeric value") from error
    numbers = {field: number if number != 0 else 0.0 for field, number in numbers.items()}
    if not all(math.isfinite(number) for number in numbers.values()):
        raise ValueError("Missing/nonfinite OHLCV")
    if min(numbers[k] for k in FIELDS[:-1]) <= 0 or numbers["volume"] < 0:
        raise ValueError("Nonpositive price or negative volume")
    if numbers["high"] < max(numbers[k] for k in ("open", "low", "close")):
        raise ValueError("Inconsistent high")
    if numbers["low"] > min(numbers[k] for k in ("open", "high", "close")):
        raise ValueError("Inconsistent low")
    return numbers


@dataclass(frozen=True)
class SessionCalendar:
    """Finite explicit session closes and covered interval, never guessed holidays.

    Coverage uses [start, end); available_at is the declared earliest expected
    delivery time, not the individual observation's actual delivery time.
    """

    id: str
    start: datetime
    end: datetime
    closes: tuple[datetime, ...]
    delivery_delay: timedelta = timedelta(0)

    def __post_init__(self) -> None:
        start, end = instant(self.start), instant(self.end)
        closes = tuple(sorted(instant(x) for x in self.closes))
        if not self.id or self.id == UTC_DAILY or start >= end or self.delivery_delay < timedelta(0):
            raise ValueError("Invalid session calendar")
        if len(set(closes)) != len(closes) or any(not start <= x < end for x in closes):
            raise ValueError("Duplicate or out-of-range session close")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "closes", closes)


class LocalBars:
    """Immutable validated rows; no forward fill, revision repair or network calls.

    Only raw/unadjusted price observations are supported here. Corporate-action
    accounting belongs to a later engine feature.
    """

    def __init__(self, rows: Iterable[Observation], *, source_revision: str, source_sha256: str,
                 license: str, price_unit: str, volume_unit: str,
                 calendar: SessionCalendar | None = None,
                 delivery_delay: timedelta = timedelta(0),
                 provider_id: str = MANIFEST.id,
                 availability_policy: str = "explicit_observation_timestamp") -> None:
        if not all((source_revision, license, price_unit, volume_unit, provider_id, availability_policy)):
            raise ValueError("Explicit source revision, license and units required")
        if len(source_sha256) != 64 or any(x not in "0123456789abcdef" for x in source_sha256):
            raise ValueError("Expected lowercase SHA-256 for source")
        if delivery_delay < timedelta(0) or (calendar is not None and delivery_delay):
            raise ValueError("Invalid delivery delay; session calendars specify their own")
        delay = delivery_delay if calendar is None else calendar.delivery_delay
        index: dict[tuple[str, datetime], Observation] = {}
        for raw in rows:
            row = Observation(asset_key(raw.asset), raw.observed_at, raw.available_at,
                              _validate_values(raw.values))
            if calendar is None and row.observed_at.time() != datetime.min.time():
                raise ValueError("UTC daily bar must be timestamped at its UTC close")
            if calendar is not None and row.observed_at not in calendar.closes:
                raise ValueError("Bar outside declared sessions")
            if row.available_at < row.observed_at + delay:
                raise ValueError("Bar availability precedes declared delivery")
            key = (row.asset, row.observed_at)
            if key in index:
                raise ValueError("Duplicate asset/time bar")
            index[key] = row
        if not index:
            raise ValueError("Expected at least one bar")
        self._index = index
        self._assets = frozenset(asset for asset, _ in index)
        self._calendar = calendar
        self._delay = delay
        self._provider_id = provider_id
        self._availability_policy = availability_policy
        self._source_revision = source_revision
        self._source_sha256 = source_sha256
        self._license = license
        self._units = {**dict.fromkeys(FIELDS[:-1], price_unit), "volume": volume_unit}

    def snapshot(self, request: DataRequest) -> DatasetSnapshot:
        assets = tuple(sorted(asset_key(asset) for asset in request.assets))
        if not assets or len(assets) != len(set(assets)) or not set(assets) <= self._assets:
            raise ValueError("Empty, duplicate or unknown requested assets")
        calendar = self._calendar
        if request.calendar != (UTC_DAILY if calendar is None else calendar.id):
            raise ValueError("Calendar mismatch")
        request = DataRequest(assets, request.start, request.end, request.as_of, request.calendar)
        if calendar is None:
            close = request.start.replace(hour=0, minute=0, second=0, microsecond=0)
            if close < request.start:
                close += DAY
            closes = []
            while close < request.end and close <= request.as_of:
                closes.append(close)
                close += DAY
        else:
            if not calendar.start <= request.start < request.end <= calendar.end:
                raise ValueError("Request exceeds explicit calendar coverage")
            closes = [x for x in calendar.closes if request.start <= x < request.end]

        selected = []
        for asset in assets:
            for close in closes:
                row = self._index.get((asset, close))
                # A future publication must not change the historical behavior
                # compared with an identical source that lacks that bar.
                if row is None or row.available_at > request.as_of:
                    if close + self._delay <= request.as_of:
                        raise ValueError(f"Missing expected bar for {asset} at {close.isoformat()}")
                else:
                    selected.append(row)
        payload = {
            "schema": 1, "calendar": request.calendar, "assets": assets,
            "start": request.start.isoformat(), "end": request.end.isoformat(),
            "as_of": request.as_of.isoformat(), "units": self._units, "adjustment": "raw",
            "missing": "reject_expected_matured",
            "delivery_delay_seconds": self._delay.total_seconds(),
            "expected_matured_closes": [x.isoformat() for x in closes if x + self._delay <= request.as_of],
            "rows": [(r.asset, r.observed_at.isoformat(), r.available_at.isoformat(),
                      dict(r.values)) for r in selected],
        }
        metadata = SnapshotMetadata(
            self._provider_id, self._source_revision, self._source_sha256, _digest(payload),
            self._license, request.calendar, self._units, "raw/unadjusted",
            "reject_expected_matured", self._availability_policy,
        )
        return DatasetSnapshot(request, tuple(selected), metadata)


def _from_records(records: Iterable[Mapping[str, object]]) -> tuple[Observation, ...]:
    expected = {"asset", "observed_at", "available_at", *FIELDS}
    rows = []
    for record in records:
        if set(record) != expected or any(record[key] is None or (isinstance(record[key], str) and record[key] == "") for key in expected):
            raise ValueError("Incomplete or unexpected canonical OHLCV columns")
        rows.append(Observation(asset_key(record["asset"]), instant(record["observed_at"]),
                                instant(record["available_at"]),
                                _validate_values({key: record[key] for key in FIELDS})))
    return tuple(rows)


class FileBars(LocalBars):
    """Read the input once; hash the exact bytes consumed.

    CSV is dependency-free. Parquet uses pandas plus a separately installed
    pyarrow or fastparquet backend; importing this adapter does not import either.
    """

    def __init__(self, path: str | Path, **kwargs) -> None:
        path = Path(path)
        data = path.read_bytes()
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
            if reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("Missing or duplicate CSV headers")
            records = list(reader)
        elif path.suffix.lower() == ".parquet":
            try:
                import pandas as pd
                frame = pd.read_parquet(io.BytesIO(data))
                if frame.columns.has_duplicates:
                    raise ValueError("Duplicate Parquet columns")
                records = frame.to_dict(orient="records")
            except ImportError as error:
                raise RuntimeError("Parquet requires pandas and pyarrow or fastparquet") from error
        else:
            raise ValueError("Expected .csv or .parquet file")
        super().__init__(_from_records(records), source_sha256=hashlib.sha256(data).hexdigest(),
                         **kwargs)


class SyntheticBars(LocalBars):
    """Deterministic 85-day fixture, generated without vendors or network."""

    manifest = ComponentManifest(
        id="finthesis/synthetic-bars", family="dataset", version="0.1.0",
        description="Deterministic 85-day synthetic fixture", license="MIT",
        capabilities=("snapshot", "ohlcv"),
    )

    def __init__(self) -> None:
        start = datetime(2024, 1, 2, tzinfo=timezone.utc)
        rows = tuple(Observation("BTC-USD", start + i * DAY, start + i * DAY,
                                 dict(zip(FIELDS, (99 + i, 102 + i, 98 + i, 100 + i, 1000 + i))))
                     for i in range(85))
        super().__init__(rows, source_revision="synthetic-85-v1",
                         source_sha256=_digest([(r.asset, r.observed_at.isoformat(),
                                                dict(r.values)) for r in rows]),
                         license="MIT", price_unit="USD/BTC", volume_unit="synthetic units",
                         provider_id=self.manifest.id,
                         availability_policy="synthetic_at_bar_close")
