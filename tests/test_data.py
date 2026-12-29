import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from btc_forecast.data import validate_ohlcv, write_cache, read_cache
from tests.fixtures import bars

class DataTests(unittest.TestCase):
    def test_round_trip(self):
        df = validate_ohlcv(bars(10))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"ohlcv.csv"
            write_cache(df, path)
            pd.testing.assert_frame_equal(df, read_cache(path), check_freq=False)
    def test_invalid(self):
        df = bars(10)
        cases = [df.drop(df.index[2]), pd.concat([df,df.iloc[:1]]),
                 df.assign(Close=np.nan), df.assign(High=1), df.assign(Volume=-1),
                 df.drop(columns="Close")]
        for case in cases:
            with self.subTest(case=case.shape):
                with self.assertRaises(ValueError):
                    validate_ohlcv(case)
    def test_utc_sort(self):
        result=validate_ohlcv(bars(5).iloc[::-1])
        self.assertTrue(result.index.is_monotonic_increasing)
        self.assertEqual(str(result.index.tz), "UTC")

    def test_mixed_iso_date_labels(self):
        from tests.fixtures import bars
        frame=bars(4)
        frame.index=[d.strftime("%Y-%m-%d") if i%2 else d.isoformat() for i,d in enumerate(frame.index)]
        self.assertEqual(len(validate_ohlcv(frame)),4)
