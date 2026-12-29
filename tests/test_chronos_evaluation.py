import unittest
import pandas as pd
import numpy as np
from btc_forecast.chronos_evaluation import pinball,paired_mae_interval

class EvalTests(unittest.TestCase):
    def test_pinball_and_matched_uncertainty(self):
        self.assertAlmostEqual(pinball([1,3],[2,2],.5),.5)
        d=pd.date_range("2024-01-01",periods=30,tz="UTC")
        base=pd.DataFrame({"target_date":d,"actual":100.,"forecast":104.})
        variant=base.assign(forecast=102.)
        result=paired_mae_interval(base,variant)
        self.assertEqual(result["delta_mae_usd"],-2)
        self.assertEqual(result["ci95_low"],-2)
        self.assertEqual(result["ci95_high"],-2)
        with self.assertRaisesRegex(ValueError,"Unmatched"):
            paired_mae_interval(base,variant.assign(target_date=d+pd.Timedelta(days=1)))
