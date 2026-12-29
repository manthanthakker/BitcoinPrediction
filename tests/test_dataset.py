import unittest
import pandas as pd
from btc_forecast.dataset import make_dataset, FEATURES
from tests.fixtures import bars
class DatasetTests(unittest.TestCase):
    def test_targets_timestamps(self):
        df=bars()
        result=make_dataset(df)
        row=result.rows.iloc[0]
        self.assertEqual(row.target_date,row.origin+pd.Timedelta(days=1))
        self.assertEqual(row.target_price,df.loc[row.target_date,"Close"])
        self.assertAlmostEqual(row.target_return,row.target_price/row.close-1)
        self.assertEqual(result.latest.iloc[0].origin,df.index[-1])
        self.assertNotIn("target_price",result.latest)
    def test_future_does_not_change_features(self):
        df=bars(100)
        short=make_dataset(df.iloc[:70]).latest
        full=make_dataset(df).rows.loc[short.index,FEATURES]
        pd.testing.assert_frame_equal(short[FEATURES],full,check_freq=False)
    def test_insufficient_history(self):
        with self.assertRaises(ValueError): make_dataset(bars(20))
