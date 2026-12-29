import unittest
import tempfile
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from btc_forecast.models import get_models
from btc_forecast.backtest import walk_forward,metrics
from btc_forecast.data import write_cache
from tests.fixtures import bars

class ModelTests(unittest.TestCase):
    def test_comparable_models(self):
        # Actual RF + ARIMA + LSTM fit, same target dates as baselines.
        names=["persistence","moving_average","random_forest","arima","lstm"]
        result=walk_forward(bars(70),get_models(names,epochs=1),max_origins=1)
        scores=metrics(result)
        self.assertEqual(set(scores.model),set(names))
        self.assertTrue(np.isfinite(scores.rmse_usd).all())
        self.assertEqual(set(scores["count"]),{1})
    def test_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=Path(temp)/"data.csv";out=Path(temp)/"report"
            write_cache(bars(70),cache)
            subprocess.run([sys.executable,"-B","-m","btc_forecast","backtest",
                            "--cache",str(cache),"--out",str(out),"--models",
                            "persistence","random_forest","--max-origins","2"],
                           check=True,capture_output=True,text=True)
            self.assertEqual(len(pd.read_csv(out/"predictions.csv")),4)
            self.assertEqual(len(pd.read_csv(out/"metrics.csv")),2)
