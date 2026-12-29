import unittest
import pandas as pd
from btc_forecast.backtest import walk_forward,metrics
from btc_forecast.baselines import Persistence,MovingAverage
from tests.fixtures import bars
class BacktestTests(unittest.TestCase):
    def test_shared_dates_and_causal_inputs(self):
        data=bars(75)
        class Spy:
            name="spy"; version="spy-v1"
            def forecast(self,h,features):
                assert features.latest.iloc[0].origin==h.index[-1]
                assert features.rows.target_date.max()<=h.index[-1]
                return h.Close.iloc[-1]
        result=walk_forward(data,[Persistence(),Spy()],min_train=50,max_origins=5)
        self.assertEqual(len(result),10)
        self.assertTrue((result.target_date-result.origin==pd.Timedelta(days=1)).all())
        self.assertEqual(list(result.groupby("model").size()),[5,5])
        self.assertTrue((result.actual==result.target_date.map(data.Close)).all())
        report=metrics(result)
        self.assertEqual(set(report["count"]),{5})
        self.assertEqual(report.rmse_usd.nunique(),1)
    def test_incomplete_and_duplicate_comparisons_rejected(self):
        result=walk_forward(bars(70),[Persistence(),MovingAverage()],max_origins=3)
        with self.assertRaises(ValueError): metrics(result.iloc[:-1])
        with self.assertRaises(ValueError): metrics(pd.concat([result,result.iloc[:1]]))
