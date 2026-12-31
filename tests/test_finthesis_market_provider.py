"""Offline provider capture tests; no credentials or network access."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from finthesis.components.datasets.market_provider import AlpacaCapturedBars, CALENDAR
from finthesis.components.datasets.local import SessionCalendar
from finthesis.core.contracts import DataRequest, DatasetProvider

NY=ZoneInfo("America/New_York")
FIRST=datetime(2024,11,2,tzinfo=NY) # Nov 1 bar end
LAST=datetime(2024,11,5,tzinfo=NY)  # Nov 4 bar end, after DST
START=FIRST-timedelta(hours=1)
END=LAST+timedelta(hours=1)
NOW=END+timedelta(hours=1)
CLOSES=(FIRST,LAST)
CAL=SessionCalendar(CALENDAR,START,END,CLOSES)
ASSETS=("AAA","BBB")

def bar(close,value=10):
    return {"t":(close-timedelta(days=1)).isoformat(),"o":value,"h":value+1,
            "l":value-1,"c":value,"v":100}

def request(cutoff=NOW):
    return DataRequest(ASSETS,START,END,cutoff,CALENDAR)

class MarketProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now=NOW
        self.calls=[]
        self.pages=[{"bars":{"AAA":[bar(FIRST),bar(LAST)]},"next_page_token":"next"},
                    {"bars":{"BBB":[bar(FIRST),bar(LAST)]},"next_page_token":None}]

    def transport(self,params,headers,timeout):
        self.calls.append((params,headers,timeout))
        return self.pages.pop(0)

    def adapter(self,**kw):
        config=dict(cache_dir=self.temp.name,account_namespace="local-user",calendar=CAL,
                    rights_confirmed=True,network_enabled=True,feed="iex",
                    clock=lambda:self.now,transport=self.transport)
        config.update(kw)
        return AlpacaCapturedBars(**config)

    def capture(self,adapter):
        return adapter.capture(assets=ASSETS,start=START,end=END,key_id="mock-key",secret_key="mock-secret")

    def test_descriptor_opt_in_and_metadata_only(self):
        from finthesis.core.catalog import ALPACA_CAPTURED_BARS,builtin_registry
        from finthesis.components.datasets.market_provider import MANIFEST
        reg=builtin_registry()
        with self.assertRaises(LookupError):
            reg.lookup(MANIFEST.id)
        reg.register(ALPACA_CAPTURED_BARS)
        with patch("builtins.__import__",side_effect=AssertionError("discovery must not import plugins")):
            discovered=reg.inspect(MANIFEST.id,version=MANIFEST.version)
        self.assertFalse(discovered["network_required"])
        self.assertIn("explicit-network-capture",discovered["capabilities"])
        self.assertEqual(ALPACA_CAPTURED_BARS.manifest,MANIFEST)
        self.assertNotIn("key_id",discovered["parameters"]["properties"])
        self.assertNotIn("secret_key",discovered["parameters"]["properties"])

    def test_capture_raw_paginated_and_offline_exact_cutoff(self):
        a=self.adapter()
        self.assertIsInstance(a,DatasetProvider)
        with self.assertRaisesRegex(ValueError,"No captured vintage"):
            a.snapshot(request())
        captured=self.capture(a)
        self.assertEqual(captured.request.as_of,NOW.astimezone(timezone.utc))
        self.assertEqual(len(captured.observations),4)
        self.assertEqual([x.observed_at.hour for x in captured.observations],[4,5,4,5])
        self.assertTrue(all(x.available_at==captured.request.as_of for x in captured.observations))
        self.assertEqual(captured.metadata.adjustment_policy,"raw/unadjusted")
        self.assertIn("receipt_time_only",captured.metadata.availability_policy)
        self.assertEqual(self.calls[0][0]["adjustment"],"raw")
        self.assertEqual(self.calls[0][0]["asof"],"-")
        self.assertEqual(self.calls[1][0]["page_token"],"next")
        with self.assertRaisesRegex(ValueError,"No captured vintage"):
            a.snapshot(request(NOW-timedelta(microseconds=1)))
        read=self.adapter(network_enabled=False)
        with patch.object(read,"transport",side_effect=AssertionError("network forbidden")):
            self.assertEqual(read.snapshot(request()),captured)
            with self.assertRaisesRegex(ValueError,"Network capture disabled|Network capture is disabled"):
                self.capture(read)
        for path in Path(self.temp.name).rglob("*.json"):
            self.assertNotIn("mock-secret",path.read_text())
            self.assertNotIn("mock-key",path.read_text())

    def test_revision_vintage_and_mismatched_scope(self):
        a=self.adapter()
        original=self.capture(a)
        self.now=NOW+timedelta(days=1)
        self.pages=[{"bars":{asset:[bar(FIRST,20),bar(LAST,20)] for asset in ASSETS},
                     "next_page_token":None}]
        revision=self.capture(a)
        self.assertEqual(a.snapshot(request()),original)
        self.assertEqual(a.snapshot(request(self.now)),revision)
        self.assertNotEqual(original.metadata.source_sha256,revision.metadata.source_sha256)
        with self.assertRaisesRegex(ValueError,"No captured vintage"):
            self.adapter(feed="sip").snapshot(request())
        with self.assertRaisesRegex(ValueError,"No captured vintage"):
            self.adapter(account_namespace="other-user").snapshot(request())
        with self.assertRaisesRegex(ValueError,"Future cutoff"):
            a.snapshot(request(self.now+timedelta(days=1)))

    def test_missing_duplicates_wrong_timestamps_or_adjustment_rejected(self):
        for bars in ({"AAA":[bar(FIRST),bar(LAST)]},
                     {"AAA":[bar(FIRST),bar(FIRST)],"BBB":[bar(FIRST),bar(LAST)]},
                     {"AAA":[bar(FIRST),bar(LAST)],"BBB":[bar(FIRST),bar(LAST+timedelta(days=1))]},
                     {"AAA":[bar(FIRST),bar(LAST,-20)],"BBB":[bar(FIRST),bar(LAST)]}):
            self.pages=[{"bars":bars,"next_page_token":None}]
            with self.assertRaises(ValueError):
                self.capture(self.adapter())
            self.assertFalse(list(Path(self.temp.name).rglob("*.json")))
        with self.assertRaisesRegex(ValueError,"Corporate-action"):
            self.adapter(corporate_action_policy="total_return")
        with self.assertRaisesRegex(ValueError,"civil-day-end"):
            self.adapter(calendar=SessionCalendar(CALENDAR,START,END,(FIRST+timedelta(hours=1),LAST)))
        with self.assertRaisesRegex(ValueError,"rights"):
            self.adapter(rights_confirmed=False)

    def test_timeout_error_no_secret_and_corrupt_cache(self):
        def broken(*args):
            raise TimeoutError("secret credential here")
        with self.assertRaisesRegex(RuntimeError,"capture failed") as ctx:
            self.capture(self.adapter(transport=broken))
        self.assertNotIn("credential",str(ctx.exception))
        self.assertFalse(list(Path(self.temp.name).rglob("*.json")))
        a=self.adapter()
        self.capture(a)
        path,=Path(self.temp.name).rglob("*.json")
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError,"Corrupt"):
            a.snapshot(request())

    def test_symlink_and_collision_fail_closed(self):
        import os
        a=self.adapter()
        self.capture(a)
        path,=Path(self.temp.name).rglob("*.json")
        original=path.read_bytes()
        other=Path(self.temp.name)/"outside.json.bak"
        path.rename(other)
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError,"unsafe"):
            a.snapshot(request())
        self.pages=[{"bars":{asset:[bar(FIRST),bar(LAST)] for asset in ASSETS},"next_page_token":None}]
        with self.assertRaisesRegex(ValueError,"Unsafe"):
            self.capture(a)
        path.unlink()
        path.write_bytes(b"{}")
        path.chmod(0o600)
        self.pages=[{"bars":{asset:[bar(FIRST),bar(LAST)] for asset in ASSETS},"next_page_token":None}]
        with self.assertRaisesRegex(ValueError,"collision or corruption"):
            self.capture(a)
        path.write_bytes(original)
        # A repeated identical capture is safe only when the content matches.
        self.pages=[{"bars":{asset:[bar(FIRST),bar(LAST)] for asset in ASSETS},"next_page_token":None}]
        self.assertEqual(self.capture(a),a.snapshot(request()))
        scope=path.parent
        alternate=scope.with_name("outside")
        scope.rename(alternate)
        scope.symlink_to(alternate,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,"Unsafe"):
            a.snapshot(request())
        scope.unlink()
        alternate.rename(scope)
        scope.chmod(0o755)
        with self.assertRaisesRegex(ValueError,"private"):
            a.snapshot(request())

    def test_pagination_and_unfinished_intervals_fail_closed(self):
        self.pages=[{"bars":{"AAA":[bar(FIRST)]},"next_page_token":"same"},
                    {"bars":{},"next_page_token":"same"}]
        with self.assertRaisesRegex(ValueError,"pagination"):
            self.capture(self.adapter())
        self.now=FIRST
        with self.assertRaisesRegex(ValueError,"completed intervals"):
            self.capture(self.adapter())
        self.assertFalse(list(Path(self.temp.name).rglob("*.json")))

if __name__=="__main__":
    unittest.main()
