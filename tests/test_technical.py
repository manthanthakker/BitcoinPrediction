import unittest
import numpy as np
import pandas as pd
from btc_forecast.technical import feature_frame,make_research_dataset,TECHNICAL_FEATURES
from tests.fixtures import bars

class TechnicalTests(unittest.TestCase):
    def test_prefix_invariance(self):
        data=bars(150)
        prefix=feature_frame(data.iloc[:100])
        full=feature_frame(data)
        self.assertEqual(tuple(full.columns),TECHNICAL_FEATURES)
        pd.testing.assert_frame_equal(prefix,full.loc[prefix.index],check_freq=False)
        self.assertTrue(np.isfinite(full).all().all())
        self.assertTrue(full.rsi_14.between(0,100).all())
    def test_1_and_7_day_labels(self):
        data=bars(100)
        for h in (1,7):
            ds=make_research_dataset(data,h)
            row=ds.labels.iloc[0]
            self.assertEqual(row.target_date,row.origin+pd.Timedelta(days=h))
            self.assertAlmostEqual(row.target_log_return,np.log(data.Close.loc[row.target_date]/data.Close.loc[row.origin]))
            self.assertEqual(row.target_open,data.Open.loc[row.origin+pd.Timedelta(days=1)])
            self.assertEqual(ds.features.index[-1],data.index[-1])
            self.assertEqual(ds.labels.index[-1],data.index[-1]-pd.Timedelta(days=h))
            expected=np.sqrt(np.log(data.Close).diff().loc[row.origin+pd.Timedelta(days=1):row.target_date].pow(2).sum())
            self.assertAlmostEqual(row.realized_volatility,expected)
            self.assertFalse(set(ds.labels.columns)&set(ds.features.columns))
    def test_invalid_horizon_and_constant(self):
        with self.assertRaises(ValueError): make_research_dataset(bars(100),2)
        data=bars(70)
        data[["Open","High","Low","Close"]]=100.
        result=feature_frame(data)
        self.assertEqual(result.rsi_14.iloc[-1],50)
        self.assertEqual(result.atr_14_ratio.iloc[-1],0)
