import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from btc_forecast.api import create_app
from btc_forecast.backtest import walk_forward,metrics
from btc_forecast.baselines import Persistence,MovingAverage
from btc_forecast.forecast import publish_forecasts
from tests.fixtures import bars
class DashboardTests(unittest.TestCase):
    def test_dashboard(self):
        data=bars(80);models=[Persistence(),MovingAverage()]
        pred=walk_forward(data,models,min_train=50,max_origins=25)
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            client=TestClient(create_app(directory))
            self.assertEqual(client.get("/").status_code,503)
            pred.to_csv(directory/"predictions.csv",index=False)
            metrics(pred).to_csv(directory/"metrics.csv",index=False)
            publish_forecasts(data,models,pred,directory/"forecast.json")
            r=client.get("/?model=persistence")
            self.assertEqual(r.status_code,200)
            self.assertIn("Actual vs predicted",r.text)
            self.assertIn("Empirical error band",r.text)
            self.assertIn("<polyline",r.text)
            self.assertEqual(client.get("/?model=unknown").status_code,404)
