import unittest
import numpy as np
import pandas as pd
from btc_forecast.chronos_windows import build_windows,common_holdout
from btc_forecast.models.chronos2 import horizon_returns
from tests.fixtures import bars

class WindowTests(unittest.TestCase):
    def test_purged_and_prefix_invariant(self):
        b=bars(600);cut=b.index[-90]
        for h in [1,7]:
            w=build_windows(b,cut,h,context_length=64,validation_days=90)
            self.assertLess(w.train_origins[-1]+pd.Timedelta(days=h),w.validation_origins[0]+pd.Timedelta(days=2-h))
            self.assertLessEqual(w.validation_origins[-1]+pd.Timedelta(days=h),cut)
            self.assertTrue((w.train_origins.to_series().diff().dropna()>=pd.Timedelta(days=h)).all())
            self.assertEqual(len(w.train[0]),64+h)
            r=horizon_returns(b,h)
            np.testing.assert_allclose(w.train[-1][-h:],r.loc[w.train_origins[-1]+pd.Timedelta(days=1):w.train_origins[-1]+pd.Timedelta(days=h)],rtol=1e-6)
            alt=b.copy();alt.loc[alt.index>cut,["Open","High","Low","Close"]]*=2
            w2=build_windows(alt,cut,h,context_length=64,validation_days=90)
            self.assertEqual(w.metadata,w2.metadata)
            for i,j in zip(w.train+w.validation,w2.train+w2.validation):np.testing.assert_array_equal(i,j)
    def test_shared_targets_and_covariates(self):
        b=bars(600);targets=common_holdout(b)
        self.assertGreaterEqual(len(targets),365)
        for h in [1,7]:
            cutoff=targets[0]-pd.Timedelta(days=h)
            self.assertEqual(cutoff+pd.Timedelta(days=h),targets[0])
            c=pd.DataFrame({"signal":np.arange(len(b))},index=b.index)
            w=build_windows(b,cutoff,h,context_length=32,validation_days=60,covariates=c)
            self.assertNotIn("future_covariates",w.validation[-1])
            self.assertEqual(len(w.validation[-1]["past_covariates"]["signal"]),32+h)
            self.assertTrue(np.isnan(w.validation[-1]["past_covariates"]["signal"][-h:]).all())
