"""Offline conformance tests for close-to-close target implementations."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import log
import unittest
from zoneinfo import ZoneInfo

from finthesis.components.tasks.direction import DirectionUpTask, MANIFEST as DIRECTION
from finthesis.components.tasks.returns import LogReturnTask, MANIFEST as RETURN
from finthesis.components.tasks.targets import SessionCalendar, target_end
from finthesis.core.label_contracts import LabelTask, SessionSchedule
from finthesis.core.contracts import (
    FeatureBatch, InferenceContext, Observation, Task, TaskRequest, TrainingContext,
)


def utc(year, month, day, hour=0):
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def bar(asset, close, price, delay=0, **values):
    return Observation(asset, close, close + timedelta(minutes=delay), {"close": price, **values})


def request(target=RETURN.id, horizon=1, unit="utc_day", calendar="utc_daily"):
    return TaskRequest(target, horizon, unit, calendar)


class TaskTargetTests(unittest.TestCase):
    def test_definitions_and_applicable_metrics(self):
        self.assertIsInstance(LogReturnTask(), Task)
        self.assertIsInstance(DirectionUpTask(), Task)
        self.assertIsInstance(LogReturnTask(), LabelTask)
        self.assertIsInstance(DirectionUpTask(), LabelTask)
        self.assertEqual(LogReturnTask().define(request()).output_kind, "point")
        self.assertEqual(DirectionUpTask().define(request(DIRECTION.id)).output_kind, "probability")
        self.assertEqual(LogReturnTask.METRICS, ("mae", "rmse"))
        self.assertEqual(DirectionUpTask.METRICS, ("brier", "log_loss"))
        for req in (
            request(DIRECTION.id),
            request(horizon=1.5),
            request(horizon=True),
            request(unit="session"),
            request(calendar="nyse"),
            request(unit="hour"),
        ):
            with self.subTest(req=req), self.assertRaises(ValueError):
                LogReturnTask().define(req)

    def test_btc_weekend_and_exact_calendar_day_horizon(self):
        friday = utc(2024, 5, 24)
        saturday = utc(2024, 5, 25)
        sunday = utc(2024, 5, 26)
        rows = (bar("BTC-USD", friday, 100), bar("BTC-USD", saturday, 110), bar("BTC-USD", sunday, 105))
        labels = LogReturnTask().labels(request(), rows, sunday)
        self.assertEqual([(x.origin_at, x.target_end) for x in labels], [(friday, saturday), (saturday, sunday)])
        self.assertAlmostEqual(labels[0].value, log(1.1))
        self.assertAlmostEqual(labels[1].value, log(105 / 110))
        self.assertEqual(target_end(request(horizon=2), friday), sunday)
        self.assertEqual(LogReturnTask().labels(request(horizon=2), rows, sunday)[0].target_end, sunday)

    def test_session_weekend_holiday_early_close_and_dst(self):
        ny = ZoneInfo("America/New_York")
        friday = datetime(2024, 5, 24, 16, tzinfo=ny)
        tuesday = datetime(2024, 5, 28, 16, tzinfo=ny)  # Monday Memorial Day closure
        wednesday = datetime(2024, 5, 29, 16, tzinfo=ny)
        schedule = SessionCalendar("xnys", (friday, tuesday, wednesday))
        req = request(unit="session", calendar="xnys")
        self.assertEqual(target_end(req, friday, schedule), tuesday)
        self.assertIsNone(target_end(req, wednesday, schedule))
        rows = (bar("QQQ", friday, 100, 1), bar("QQQ", tuesday, 105, 1))
        labels = LogReturnTask().labels(req, rows, tuesday + timedelta(minutes=1), calendar=schedule)
        self.assertEqual(labels[0].origin_at, friday + timedelta(minutes=1))
        self.assertEqual(labels[0].target_end, tuesday)
        self.assertEqual(labels[0].settled_at, tuesday + timedelta(minutes=1))
        self.assertEqual(target_end(request(horizon=2, unit="session", calendar="xnys"), friday, schedule), wednesday)
        dst_before = datetime(2024, 3, 8, 16, tzinfo=ny)
        dst_after = datetime(2024, 3, 11, 16, tzinfo=ny)
        self.assertEqual(target_end(req, dst_before, SessionCalendar("xnys", (dst_before, dst_after))),
                         utc(2024, 3, 11, 20))
        early = datetime(2024, 11, 29, 13, tzinfo=ny)
        prev = datetime(2024, 11, 27, 16, tzinfo=ny)
        self.assertEqual(target_end(req, prev, SessionCalendar("xnys", (prev, early))), utc(2024, 11, 29, 18))

    def test_structural_schedule_can_be_passed_from_any_provider(self):
        @dataclass(frozen=True)
        class ProviderSchedule:
            id: str
            closes: tuple[datetime, ...]
            provider_detail: str = "provider-specific metadata"

        d1, d2 = utc(2024, 1, 1), utc(2024, 1, 2)
        schedule = ProviderSchedule("exchange", (d1, d2))
        self.assertIsInstance(schedule, SessionSchedule)
        req = request(unit="session", calendar="exchange")
        rows = (bar("A", d1, 100), bar("A", d2, 110))
        self.assertEqual(LogReturnTask().labels(req, rows, d2, calendar=schedule)[0].target_end, d2)
        with self.assertRaises(ValueError):
            target_end(req, d1, ProviderSchedule("exchange", (d2, d1)))

    def test_missing_endpoint_does_not_shift_horizon(self):
        day1, day3 = utc(2024, 1, 1), utc(2024, 1, 3)
        rows = (bar("BTC-USD", day1, 100), bar("BTC-USD", day3, 120))
        self.assertEqual(LogReturnTask().labels(request(), rows, day3), ())
        self.assertEqual(LogReturnTask().labels(request(horizon=2), rows, day3)[0].target_end, day3)
        schedule = SessionCalendar("explicit", (day1, day1 + timedelta(days=1), day3))
        self.assertEqual(LogReturnTask().labels(request(unit="session", calendar="explicit"), rows, day3,
                                               calendar=schedule), ())

    def test_cutoff_and_inference_separation(self):
        day1, day2 = utc(2024, 1, 1), utc(2024, 1, 2)
        rows = (bar("BTC-USD", day1, 100), bar("BTC-USD", day2, 110, delay=5))
        definition = LogReturnTask().define(request())
        self.assertEqual(LogReturnTask().labels(request(), rows, day2), ())
        self.assertEqual(LogReturnTask().labels(request(), rows, day2 + timedelta(minutes=4)), ())
        eligible = LogReturnTask().labels(request(), rows, day2 + timedelta(minutes=5))
        self.assertEqual(len(eligible), 1)
        self.assertEqual(eligible[0].settled_at, day2 + timedelta(minutes=5))
        context = InferenceContext(day1, definition, FeatureBatch((rows[0],)))
        self.assertFalse(hasattr(context, "labels"))
        with self.assertRaisesRegex(ValueError, "not settled"):
            TrainingContext(day2, definition, FeatureBatch((rows[0],)), eligible)
        self.assertEqual(TrainingContext(day2 + timedelta(minutes=5), definition,
                                         FeatureBatch((rows[0],)), eligible).labels, eligible)

    def test_direction_ties_down_and_up_and_multi_asset_order(self):
        d1, d2, d3 = utc(2024, 1, 1), utc(2024, 1, 2), utc(2024, 1, 3)
        rows = (bar("Z", d3, 100), bar("A", d2, 110), bar("Z", d1, 100), bar("A", d1, 100),
                bar("Z", d2, 100), bar("A", d3, 90))
        labels = DirectionUpTask().labels(request(DIRECTION.id), rows, d3)
        self.assertEqual([(x.asset, x.value) for x in labels], [("A", 1.0), ("A", 0.0), ("Z", 0.0), ("Z", 0.0)])

    def test_explicit_adjusted_price_field(self):
        d1, d2 = utc(2024, 1, 1), utc(2024, 1, 2)
        rows = (bar("A", d1, 100, adjusted_close=50), bar("A", d2, 55, adjusted_close=55))
        raw = LogReturnTask().labels(request(), rows, d2)[0].value
        adjusted = LogReturnTask().labels(request(), rows, d2, price_field="adjusted_close")[0].value
        self.assertLess(raw, 0)
        self.assertAlmostEqual(adjusted, log(1.1))

    def test_reject_invalid_visible_rows_but_ignore_unavailable_values(self):
        d1, d2 = utc(2024, 1, 1), utc(2024, 1, 2)
        for price in (0, -1, float("nan"), float("inf"), True, "100"):
            with self.subTest(price=price), self.assertRaises(ValueError):
                LogReturnTask().labels(request(), (bar("A", d1, price),), d1)
        good = bar("A", d1, 100)
        self.assertEqual(LogReturnTask().labels(request(), (good, bar("A", d2, float("nan"))), d1), ())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            LogReturnTask().labels(request(), (good, good), d1)
        with self.assertRaisesRegex(ValueError, "midnight"):
            LogReturnTask().labels(request(), (bar("A", utc(2024, 1, 1, 1), 100),), d2)

    def test_calendar_validation(self):
        d1, d2 = utc(2024, 1, 1), utc(2024, 1, 2)
        req = request(unit="session", calendar="xnys")
        with self.assertRaises(ValueError):
            target_end(req, d1)
        with self.assertRaises(ValueError):
            target_end(req, d1, SessionCalendar("other", (d1, d2)))
        with self.assertRaises(ValueError):
            target_end(req, d1, SessionCalendar("xnys", (d2,)))
        with self.assertRaises(ValueError):
            SessionCalendar("xnys", (d2, d1))
        with self.assertRaises(ValueError):
            SessionCalendar("xnys", (d1, d1))
        with self.assertRaises(ValueError):
            SessionCalendar("xnys", (datetime(2024, 1, 1),))
        with self.assertRaises(ValueError):
            target_end(request(), d1, SessionCalendar("xnys", (d1, d2)))

    def test_delayed_origin_does_not_create_nonfuture_forecast(self):
        d1, d2 = utc(2024, 1, 1), utc(2024, 1, 2)
        rows = (bar("A", d1, 100, 24 * 60), bar("A", d2, 110))
        self.assertEqual(LogReturnTask().labels(request(), rows, d2), ())

    def test_duplicate_decision_timestamp_rejected(self):
        d1, d2, d3, d4 = [utc(2024, 1, n) for n in (1, 2, 3, 4)]
        rows = (bar("A", d1, 100, 24 * 60 + 1), bar("A", d2, 105, 1),
                bar("A", d3, 110), bar("A", d4, 115))
        with self.assertRaisesRegex(ValueError, "duplicate label decision"):
            LogReturnTask().labels(request(horizon=2), rows, d4)


if __name__ == "__main__":
    unittest.main()
