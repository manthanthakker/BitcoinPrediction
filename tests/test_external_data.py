import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd

from btc_forecast.external_data import SOURCES, dates, download, sync, validate


class ExternalCacheTests(unittest.TestCase):
    def test_incremental_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            def fake(source,a,b):
                calls.append((a,b))
                frame = pd.DataFrame({"value": 4.0}, index=pd.date_range(a,b-pd.Timedelta(days=1)))
                return frame, [("https://example.invalid", b"synthetic")]
            first = sync("fred:DGS10","2024-01-02","2024-01-04",tmp,fetch=fake)
            reused = sync("fred:DGS10","2024-01-02","2024-01-03",tmp,fetch=fake)
            self.assertEqual(first,reused)
            self.assertEqual(len(calls),1)
            extended = sync("fred:DGS10","2024-01-01","2024-01-05",tmp,fetch=fake)
            self.assertEqual(len(calls),3)
            self.assertEqual(extended["processed"]["rows"],4)
            path = Path(tmp)/"fred_DGS10"/extended["processed"]["path"]
            path.write_text("tampered")
            with self.assertRaisesRegex(ValueError,"checksum"):
                sync("fred:DGS10","2024-01-02","2024-01-03",tmp,fetch=fake)

    def test_fail_closed(self):
        a,b = dates("2024-01-01","2024-01-04")
        s = SOURCES["fred:DGS10"]
        frame = pd.DataFrame({"value":[4.]}, index=[a])
        with self.assertRaisesRegex(ValueError,"Missing coverage"):
            validate(frame,s,a,b)
        _, gaps = validate(frame,s,a,b,allow_gaps=True)
        self.assertEqual(gaps,["2024-01-02","2024-01-03"])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            validate(pd.concat([frame,frame]),s,a,b,allow_gaps=True)
        frame.iloc[0,0] = float("nan")
        with self.assertRaisesRegex(ValueError,"non-finite"):
            validate(frame,s,a,b,allow_gaps=True)

    def test_fred_source(self):
        a,b = dates("2024-01-02","2024-01-04")
        frame, raw = download(SOURCES["fred:DGS10"],a,b,
            read=lambda url: b"observation_date,DGS10\n2024-01-02,4\n2024-01-03,4.1\n")
        self.assertEqual(len(validate(frame,SOURCES["fred:DGS10"],a,b)[0]),2)
        self.assertIn("coed=2024-01-03",raw[0][0])

    def test_coinmetrics_source(self):
        a,b = dates("2024-01-02","2024-01-04")
        data = b"time,AdrActCnt,TxCnt,SplyCur,CapMrktCurUSD,CapMVRVCur\n2024-01-02,1,2,3,4,5\n2024-01-03,2,3,4,5,6\n"
        frame, _ = download(SOURCES["coinmetrics:btc"],a,b,read=lambda _:data)
        self.assertEqual(len(validate(frame,SOURCES["coinmetrics:btc"],a,b)[0]),2)

    def test_binance(self):
        a,b = dates("2024-01-01","2024-01-02")
        def zipped(payload):
            out = io.BytesIO()
            with zipfile.ZipFile(out,"w") as z:
                z.writestr("data.csv",payload)
            return out.getvalue()
        fixtures = {
            "fundingRate":"calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.001\n",
            "metrics":"create_time,sum_open_interest,sum_open_interest_value\n2024-01-01 00:00:00,1,2\n",
            "markPriceKlines":"open_time,open,high,low,close\n1704067200000,10,12,9,11\n",
            "indexPriceKlines":"open_time,open,high,low,close\n1704067200000,10,12,9,10\n",
        }
        def read(url):
            return zipped(next(value for name,value in fixtures.items() if name in url))
        for key in ("funding","open_interest","basis"):
            source = SOURCES["binance:"+key]
            frame, _ = download(source,a,b,read=read)
            self.assertEqual(len(validate(frame,source,a,b)[0]),1)

    def test_multiyear_partition_mixed_iso_and_reuse(self):
        from btc_forecast.external_data import load_cached
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def fake(source,a,b):
                calls.append((a,b))
                days=pd.date_range(a,b-pd.Timedelta(days=1))
                dates=[d.strftime("%Y-%m-%d") if i%2 else d.isoformat() for i,d in enumerate(days)]
                return pd.DataFrame({"AdrActCnt":1.,"TxCnt":2.,"SplyCur":3.,"CapMrktCurUSD":4.,"CapMVRVCur":5.},index=dates),[("https://example.invalid",str((a,b)).encode())]
            m=sync("coinmetrics:btc","2022-12-31","2025-01-02",tmp,fetch=fake)
            self.assertEqual(len(calls),4)
            self.assertEqual(len(m["partitions"]),4)
            self.assertEqual(m["version"],2)
            self.assertEqual(m["processed"]["rows"],733)
            frame,manifest=load_cached("coinmetrics:btc",tmp,"2023-01-01","2025-01-01")
            self.assertEqual(len(frame),731)
            self.assertEqual(m,manifest)
            self.assertEqual(sync("coinmetrics:btc","2023-01-01","2025-01-01",tmp,fetch=fake),m)
            self.assertEqual(len(calls),4)
            partition=Path(tmp)/"coinmetrics_btc"/m["partitions"][1]["path"]
            partition.write_text("tampered")
            with self.assertRaisesRegex(ValueError,"checksum"):
                load_cached("coinmetrics:btc",tmp)

    def test_binance_provider_monthly_request_bound(self):
        from btc_forecast.external_data import request_partitions
        a,b=dates("2024-01-01","2024-04-01")
        parts=list(request_partitions(SOURCES["binance:open_interest"],a,b))
        self.assertTrue(all((hi-lo).days<=31 for lo,hi in parts))
        self.assertEqual(parts[0][0],a)
        self.assertEqual(parts[-1][1],b)
        self.assertTrue(all(x[1]==y[0] for x,y in zip(parts,parts[1:])))
