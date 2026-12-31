"""Offline reference tests for dataset-provider contracts."""

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finthesis.components.datasets.legacy_btc import LegacyBTCBars
from finthesis.components.datasets.local import (
    FIELDS, FileBars, LocalBars, SessionCalendar, SyntheticBars, UTC_DAILY,
)
from finthesis.core.contracts import DataRequest, DatasetProvider, Observation

FIXTURES = Path(__file__).parent / "fixtures"
UTC = timezone.utc
DAY = timedelta(days=1)
D = datetime(2024, 1, 2, tzinfo=UTC)
VALUES = {"open": 99, "high": 102, "low": 98, "close": 100, "volume": 1000}
META = dict(source_revision="fixture-v1", license="MIT", price_unit="USD",
            volume_unit="shares")
HEADER = ("asset", "observed_at", "available_at", *FIELDS)


def req(start=D, end=D + 3 * DAY, cutoff=D + DAY, asset="BTC-USD", calendar=UTC_DAILY):
    return DataRequest((asset,), start, end, cutoff, calendar)


def row(day=D, *, available=None, values=VALUES, asset="BTC-USD"):
    return Observation(asset, day, available or day, values)


def provider(rows, **kwargs):
    return LocalBars(rows, source_sha256="0" * 64, **META, **kwargs)


def record(bar):
    return {"asset": bar.asset, "observed_at": bar.observed_at.isoformat(),
            "available_at": bar.available_at.isoformat(), **bar.values}


class DatasetTests(unittest.TestCase):
    def test_synthetic_and_legacy_use_actual_close_and_match_ohlcv(self):
        synthetic = SyntheticBars()
        self.assertIsInstance(synthetic, DatasetProvider)
        legacy = LegacyBTCBars(FIXTURES / "synthetic_crypto_daily.csv",
                               source_revision="fixture-v1", license="MIT",
                               volume_unit="synthetic units")
        a, b = synthetic.snapshot(req()), legacy.snapshot(req())
        self.assertEqual(a.observations, b.observations)
        self.assertEqual([x.observed_at for x in b.observations], [D, D + DAY])
        self.assertEqual(a.observations[0].values["close"], 100)
        self.assertEqual(legacy.snapshot(req(cutoff=D-timedelta(seconds=1))).observations, ())
        self.assertEqual(b.metadata.source_sha256, hashlib.sha256(
            (FIXTURES / "synthetic_crypto_daily.csv").read_bytes()).hexdigest())
        self.assertEqual(a.metadata.adjustment_policy, "raw/unadjusted")
        self.assertEqual(b.metadata.availability_policy, "assumed_close_plus_delay_no_revision_history")
        delayed = LegacyBTCBars(FIXTURES / "synthetic_crypto_daily.csv",
                                source_revision="fixture-v1", license="MIT",
                                volume_unit="synthetic units", delivery_delay=timedelta(minutes=1))
        self.assertEqual(delayed.snapshot(req(cutoff=D)).observations, ())

    def test_duplicates_invalid_and_missing_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            provider([row(), row(asset=" btc-usd ")])
        for values in ({**VALUES, "volume": float("nan")}, {**VALUES, "high": 97},
                       {**VALUES, "volume": -1}, {**VALUES, "close": 0},
                       {**VALUES, "volume": None}, {**VALUES, "volume": True},
                       {key: val for key, val in VALUES.items() if key != "volume"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                provider([row(values=values)])
        with self.assertRaisesRegex(ValueError, "Missing expected"):
            provider([row(), row(D+2*DAY)]).snapshot(req())
        with self.assertRaisesRegex(ValueError, "Unknown|unknown"):
            provider([row()]).snapshot(req(asset="OTHER"))
        with self.assertRaisesRegex(ValueError, "Calendar mismatch"):
            provider([row()]).snapshot(req(calendar="exchange"))
        with self.assertRaisesRegex(ValueError, "UTC close"):
            provider([row(D+timedelta(hours=1))])

    def test_hash_order_timezone_and_future_invariance(self):
        future = row(D+2*DAY, values={**VALUES, "close": 101})
        a = provider([row(), row(D+DAY)]).snapshot(req())
        b = provider([future, row(D+DAY), row(asset=" btc-usd ")]).snapshot(req(asset="btc-usd"))
        self.assertEqual(a.metadata.snapshot_sha256, b.metadata.snapshot_sha256)
        self.assertEqual(a.observations, b.observations)
        self.assertNotEqual(a.metadata.snapshot_sha256,
                            provider([row(), row(D+DAY, values={**VALUES, "close": 101})])
                            .snapshot(req()).metadata.snapshot_sha256)
        with self.assertRaises(TypeError):
            a.metadata.units["close"] = "different"
        later = row(D+DAY, available=D+DAY+timedelta(minutes=1))
        # The existence of a delayed future row must not alter a historical
        # outcome, including failure once expected publication has matured.
        absent = provider([row()])
        delayed = provider([later, row()])
        before = req(cutoff=D+DAY-timedelta(seconds=1))
        self.assertEqual(absent.snapshot(before), delayed.snapshot(before))
        for bars in (absent, delayed):
            with self.assertRaisesRegex(ValueError, "Missing expected bar"):
                bars.snapshot(req())
        with self.assertRaisesRegex(ValueError, "Missing expected bar"):
            absent.snapshot(req(cutoff=later.available_at))
        self.assertEqual(len(delayed.snapshot(req(cutoff=later.available_at)).observations), 2)
        # Positive declared delivery delay: exact expected maturity boundary.
        configured_delay = timedelta(minutes=1)
        first = row(available=D+configured_delay)
        later = row(D+DAY, available=D+DAY+2*configured_delay)
        absent = provider([first], delivery_delay=configured_delay)
        delayed = provider([first, later], delivery_delay=configured_delay)
        self.assertEqual(absent.snapshot(req()), delayed.snapshot(req()))
        for bars in (absent, delayed):
            with self.assertRaisesRegex(ValueError, "Missing expected bar"):
                bars.snapshot(req(cutoff=D+DAY+configured_delay))
        self.assertEqual(len(delayed.snapshot(req(cutoff=later.available_at)).observations), 2)

    def test_equity_calendar_and_missing_fields(self):
        def read(name):
            with (FIXTURES / name).open() as file:
                return list(csv.DictReader(file))
        schedule = {r["SessionDate"]: datetime.fromisoformat(r["CloseUTC"])
                    for r in read("synthetic_equity_calendar.csv")}
        start = datetime(2024, 1, 12, tzinfo=UTC)
        end = datetime(2024, 1, 23, tzinfo=UTC)
        delay = timedelta(minutes=1)
        calendar = SessionCalendar("synthetic_exchange", start, end, tuple(schedule.values()), delay)
        source = read("synthetic_equity_bars.csv")
        def observation(raw):
            return Observation("EQUITY", schedule[raw["SessionDate"]],
                               datetime.fromisoformat(raw["AvailableAtUTC"]),
                               {k: raw[k.title()] for k in FIELDS})
        valid = [observation(raw) for raw in source[:-1]]
        with self.assertRaises(ValueError):
            provider([*valid, observation(source[-1])], calendar=calendar)
        bars = provider(valid, calendar=calendar)
        cutoff = schedule["2024-01-16"] + delay
        request = req(start=start, end=end, cutoff=cutoff, asset="EQUITY", calendar=calendar.id)
        self.assertEqual(len(bars.snapshot(request).observations), 2)
        # January 15 holiday and weekend are not missing; January 17 is.
        with self.assertRaisesRegex(ValueError, "2024-01-17"):
            bars.snapshot(req(start=start, end=end, cutoff=schedule["2024-01-17"]+delay,
                              asset="EQUITY", calendar=calendar.id))
        with self.assertRaisesRegex(ValueError, "calendar coverage"):
            bars.snapshot(req(start=start-DAY, end=end, cutoff=cutoff,
                              asset="EQUITY", calendar=calendar.id))
        self.assertEqual(len(read("synthetic_equity_actions.csv")), 2)
        self.assertEqual(bars.snapshot(request).metadata.adjustment_policy, "raw/unadjusted")

    def test_csv_and_optional_parquet_share_normalizer(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "canonical.csv"
            records = [record(row()), record(row(D+DAY))]
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=HEADER)
                writer.writeheader()
                writer.writerows(records)
            csv_snapshot = FileBars(path, **META).snapshot(req())
            self.assertEqual(csv_snapshot.observations, (row(), row(D+DAY)))
            self.assertEqual(csv_snapshot.metadata.source_sha256,
                             hashlib.sha256(path.read_bytes()).hexdigest())
            parquet = Path(folder) / "canonical.parquet"
            # Verify real decoding if a backend is installed; otherwise exercise
            # the normalized read path with a fake decoder, and clear error path.
            try:
                pd.DataFrame(records).to_parquet(parquet)
            except ImportError:
                parquet.write_bytes(b"synthetic decoder stand-in")
                with patch("pandas.read_parquet", side_effect=ImportError("missing backend")):
                    with self.assertRaisesRegex(RuntimeError, "Parquet requires"):
                        FileBars(parquet, **META)
                with patch("pandas.read_parquet", return_value=pd.DataFrame(records)):
                    actual = FileBars(parquet, **META).snapshot(req())
            else:
                actual = FileBars(parquet, **META).snapshot(req())
            self.assertEqual(actual.metadata.snapshot_sha256, csv_snapshot.metadata.snapshot_sha256)
            path.write_text("asset,asset\nBTC-USD,BTC-USD\n")
            with self.assertRaisesRegex(ValueError, "duplicate CSV headers"):
                FileBars(path, **META)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet"),
                         "Optional real Parquet backend not installed")
    def test_real_timezone_aware_parquet_csv_parity_at_availability_cutoffs(self):
        """Actual typed Parquet timestamps, including US DST offset change."""
        ny = ZoneInfo("America/New_York")
        first_close = datetime(2024, 11, 1, 16, tzinfo=ny)
        second_close = datetime(2024, 11, 4, 16, tzinfo=ny)
        first_release = first_close + timedelta(minutes=1)
        second_release = second_close + timedelta(minutes=2)
        start = datetime(2024,11,1,tzinfo=UTC)
        end = datetime(2024,11,5,tzinfo=UTC)
        calendar = SessionCalendar("synthetic_dst_exchange", start, end,
                                   (first_close, second_close), timedelta(minutes=1))
        records = [
            {"asset":"EQUITY", "observed_at":first_close, "available_at":first_release, **VALUES},
            {"asset":"EQUITY", "observed_at":second_close, "available_at":second_release,
             **{**VALUES,"close":101}},
        ]
        with TemporaryDirectory() as folder:
            csv_path = Path(folder) / "typed.csv"
            parquet_path = Path(folder) / "typed.parquet"
            with csv_path.open("w",newline="") as file:
                writer = csv.DictWriter(file,fieldnames=HEADER)
                writer.writeheader()
                writer.writerows([{**r, "observed_at":r["observed_at"].isoformat(),
                                   "available_at":r["available_at"].isoformat()} for r in records])
            frame = pd.DataFrame(records)
            for column in ("observed_at","available_at"):
                frame[column] = pd.to_datetime(frame[column],utc=True).dt.tz_convert(ny)
            frame.to_parquet(parquet_path,index=False)
            providers = [FileBars(path,calendar=calendar,**META)
                         for path in (csv_path,parquet_path)]
            cutoff = second_close + timedelta(seconds=30)
            before = [p.snapshot(req(start=start,end=end,cutoff=cutoff,asset="EQUITY",
                                     calendar=calendar.id)) for p in providers]
            self.assertEqual(before[0].observations,before[1].observations)
            self.assertEqual(before[0].metadata.snapshot_sha256,before[1].metadata.snapshot_sha256)
            self.assertEqual(len(before[0].observations),1)
            for p in providers:
                with self.assertRaisesRegex(ValueError,"Missing expected"):
                    p.snapshot(req(start=start,end=end,cutoff=second_close+timedelta(minutes=1),
                                   asset="EQUITY",calendar=calendar.id))
            after = [p.snapshot(req(start=start,end=end,cutoff=second_release,asset="EQUITY",
                                    calendar=calendar.id)) for p in providers]
            self.assertEqual(after[0].observations,after[1].observations)
            self.assertEqual(after[0].metadata.snapshot_sha256,after[1].metadata.snapshot_sha256)
            self.assertEqual(len(after[0].observations),2)
            self.assertEqual([r.observed_at.hour for r in after[1].observations],[20,21])
            self.assertEqual(after[1].observations[-1].available_at,second_release.astimezone(UTC))
            # Compare canonical selected content, never require the different
            # serialized formats' raw source-byte hashes to match.


if __name__ == "__main__":
    unittest.main()
