import tempfile
import unittest
import subprocess
import sys
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from btc_forecast.api import create_app
from btc_forecast.data import write_cache
from btc_forecast.forecast import publish_forecasts
from btc_forecast.backtest import walk_forward
from btc_forecast.baselines import Persistence
from tests.fixtures import bars

class ForecastAPITests(unittest.TestCase):
    def test_artifact_and_api(self):
        history=bars(85)
        model=Persistence()
        prior=walk_forward(history,[model],min_train=50,max_origins=25)
        with tempfile.TemporaryDirectory() as temp:
            client=TestClient(create_app(temp))
            self.assertEqual(client.get("/health").status_code,503)
            path=Path(temp)/"forecast.json"
            records=publish_forecasts(history,[model],prior,path)
            self.assertEqual(records[0]["calibration_count"],25)
            self.assertLessEqual(records[0]["lower_usd"],records[0]["forecast_usd"])
            self.assertGreaterEqual(records[0]["upper_usd"],records[0]["forecast_usd"])
            self.assertEqual(client.get("/health").status_code,200)
            response=client.get("/forecast/persistence")
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json()["target_date"],(history.index[-1]+pd.Timedelta(days=1)).isoformat())
            self.assertEqual(client.get("/forecast/unknown").status_code,404)
            small=publish_forecasts(history,[model],prior.iloc[:2],path)
            self.assertIsNone(small[0]["lower_usd"])
            with self.assertRaises(ValueError):
                publish_forecasts(history,[model],prior.assign(target_date=history.index[-1]+pd.Timedelta(days=1)),path)

    def test_cli_forecast(self):
        data=bars(85)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            cache=root/"data.csv"
            write_cache(data,cache)
            base=[sys.executable,"-B","-m","btc_forecast"]
            subprocess.run(base+["backtest","--cache",str(cache),"--out",str(root),
                                "--models","persistence","--max-origins","20"],check=True,capture_output=True)
            subprocess.run(base+["forecast","--cache",str(cache),"--out",str(root),
                                "--models","persistence"],check=True,capture_output=True)
            self.assertEqual(TestClient(create_app(root)).get("/forecast/persistence").json()["calibration_count"],20)
