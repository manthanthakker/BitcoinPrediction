import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from btc_forecast.technical import make_research_dataset
from btc_forecast.boosted import split_settled
from btc_forecast.xgboost_model import fit_xgboost
from btc_forecast.research import latest_research_forecasts,save_json
from btc_forecast.api import create_app
from tests.fixtures import bars

class BoostedTests(unittest.TestCase):
    def test_purge(self):
        ds=make_research_dataset(bars(200),7)
        asof=ds.features.index[-15]
        split=split_settled(ds.labels,asof)
        self.assertLess(split.train.target_date.max(),split.tune.index.min())
        self.assertLess(split.fit.target_date.max(),split.calibration.index.min())
        self.assertLessEqual(split.calibration.target_date.max(),asof)
    def test_actual_xgboost_and_api(self):
        data=bars(200)
        payload=latest_research_forecasts(data,["xgboost"],[1,7])
        self.assertEqual(len(payload["forecasts"]),2)
        for row in payload["forecasts"]:
            self.assertTrue(0<=row["probability_up"]<=1)
            self.assertLessEqual(row["lower"],row["forecast"])
            self.assertGreaterEqual(row["upper"],row["forecast"])
            self.assertEqual(row["target_date"]-row["origin"],pd.Timedelta(days=row["horizon"]))
        with tempfile.TemporaryDirectory() as root:
            client=TestClient(create_app(root))
            self.assertEqual(client.get("/research/forecasts").status_code,503)
            save_json(Path(root)/"research_forecasts.json",payload)
            self.assertEqual(len(client.get("/research/forecasts").json()["forecasts"]),2)
            self.assertEqual(client.get("/research").status_code,200)
