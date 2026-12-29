import unittest
import numpy as np
from btc_forecast.technical import make_research_dataset
from btc_forecast.lightgbm_model import fit_lightgbm,explain_lightgbm
from btc_forecast.research import latest_research_forecasts
from tests.fixtures import bars
class LightGBMTests(unittest.TestCase):
    def test_shared_split_and_real_shap(self):
        data=bars(200)
        ds=make_research_dataset(data,7)
        model=fit_lightgbm(ds,ds.features.index[-1],7)
        row=ds.features.iloc[[-1]]
        explanation=explain_lightgbm(model,row)
        self.assertAlmostEqual(explanation["shap_base_log_return"]+explanation["shap_all_contributions_sum"],
                               explanation["model_log_return"],places=5)
        self.assertLessEqual(len(explanation["gain_importance"]),8)
        payload=latest_research_forecasts(data,["xgboost","lightgbm"],[1,7])
        self.assertEqual(len(payload["forecasts"]),4)
        for record in payload["forecasts"]:
            self.assertTrue(0<=record["probability_up"]<=1)
            if record["model"]=="lightgbm":
                self.assertIn("explanation",record)
        self.assertEqual(len({(r["horizon"],r["target_date"]) for r in payload["forecasts"]}),2)
