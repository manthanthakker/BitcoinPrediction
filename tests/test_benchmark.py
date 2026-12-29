import unittest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from btc_forecast.benchmark import run_benchmark,classification_metrics
from btc_forecast.research_paper import simulate_horizon
from btc_forecast.research import save_json
from btc_forecast.api import create_app
from tests.test_garch import noisy_bars
from tests.test_chronos import FakeBackend

class BenchmarkTests(unittest.TestCase):
    def test_common_targets_and_nonoverlap(self):
        data=noisy_bars(230)
        pred,curve,report=run_benchmark(data,["persistence","xgboost","lightgbm","garch","chronos"],[1,7],1,chronos_backend=FakeBackend())
        self.assertEqual(len(report["metrics"]),10)
        target_sets={tuple(g.target_date) for _,g in pred.groupby(["model","horizon"])}
        self.assertEqual(len(target_sets),1)
        for t in report["training"]:
            if "last_calibration_target" in t:
                self.assertLessEqual(pd.Timestamp(t["last_calibration_target"]),pd.Timestamp(t["fit_cutoff"]))
            if "first_calibration_origin" in t:
                self.assertLess(pd.Timestamp(t["last_fit_target"]),pd.Timestamp(t["first_calibration_origin"]))
        for _,g in curve.groupby(["model","horizon"]):
            self.assertFalse(g.date.duplicated().any())
            self.assertGreaterEqual(g.date.min(),pd.Timestamp(report["holdout_target_start"]))
        with tempfile.TemporaryDirectory() as root:
            save_json(Path(root)/"research_benchmark.json",report)
            client=TestClient(create_app(root))
            self.assertEqual(client.get("/research/benchmark").status_code,200)
            self.assertEqual(client.get("/research/benchmark/dashboard").status_code,200)
    def test_calibration_metrics(self):
        result=classification_metrics([.1,.9],[0,1])
        self.assertAlmostEqual(result["brier"],.01)
        self.assertAlmostEqual(result["ece_10_bins"],.1)
        self.assertEqual(result["classification_accuracy"],1)
    def test_costs_and_marking(self):
        data=noisy_bars(90)
        start=data.index[60];targets=pd.date_range(start,data.index[-1],freq="D",tz="UTC")
        frame=pd.DataFrame({"model":"test","origin":targets-pd.Timedelta(days=7),"target_date":targets,
                            "origin_close":100.,"forecast":110.})
        zero,a=simulate_horizon(data,frame,start,7,0,0)
        cost,b=simulate_horizon(data,frame,start,7,10,5)
        self.assertEqual(len(zero),28)
        self.assertLess(b["strategy_return"],a["strategy_return"])
        self.assertLess(b["buy_hold_return"],a["buy_hold_return"])
        self.assertEqual(zero.date.nunique(),28)

    def test_frozen_legacy_references(self):
        data=noisy_bars(230)
        pred,curve,report=run_benchmark(data,["random_forest","lstm","arima"],[7],1)
        self.assertEqual(len(report["metrics"]),3)
        self.assertEqual(len({tuple(g.target_date) for _,g in pred.groupby("model")}),1)
        for t in report["training"]:
            self.assertLess(pd.Timestamp(t["last_fit_target"]),pd.Timestamp(t["first_calibration_origin"]))
        self.assertTrue(np.isfinite(pred.forecast).all())
