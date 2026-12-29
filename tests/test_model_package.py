"""Public import compatibility and optional-dependency boundaries."""
import importlib
import subprocess
import sys
import unittest


class ModelPackageTests(unittest.TestCase):
    def test_legacy_and_canonical_imports_are_identical(self):
        pairs=(
            ("baselines","persistence","Persistence"),
            ("baselines","moving_average","MovingAverage"),
            ("models","random_forest","RandomForest"),
            ("models","arima","ARIMAForecaster"),
            ("models","lstm","LSTMForecaster"),
            ("lstm","lstm","training_sequences"),
            ("lstm","lstm","LSTMForecaster"),
            ("boosted","boosted","split_settled"),
            ("boosted","boosted","FittedBoosting"),
            ("benchmark_reference","reference","fit_reference"),
            ("benchmark_reference","reference","Reference"),
            ("benchmark_reference","arima","_frozen_arima"),
            ("benchmark_reference","lstm","_frozen_lstm"),
            ("xgboost_model","xgboost","fit_xgboost"),
            ("lightgbm_model","lightgbm","fit_lightgbm"),
            ("lightgbm_model","lightgbm","explain_lightgbm"),
            ("garch_model","garch","fit_garch"),
            ("garch_model","garch","risk_metrics"),
            ("chronos_model","chronos","fit_chronos"),
            ("chronos_model","chronos","LocalChronos"),
            ("chronos_model","chronos","REVISION"),
        )
        for old,new,name in pairs:
            with self.subTest(old=old,new=new,name=name):
                legacy=importlib.import_module(f"btc_forecast.{old}")
                canonical=importlib.import_module(f"btc_forecast.models.{new}")
                self.assertIs(getattr(legacy,name),getattr(canonical,name))

    def test_optional_dependencies_stay_lazy_and_registry_is_complete(self):
        # A fresh process avoids previous tests contaminating sys.modules.
        code = """
import sys
from btc_forecast.models import get_models
from btc_forecast.registry import default_registries
from btc_forecast.models import xgboost, lightgbm, chronos, garch
expected={'persistence','moving_average','random_forest','lstm','arima','xgboost','lightgbm','garch','chronos','chronos2','chronos2_lora','chronos2_lora_multivariate','chronos3','chronos2_ablation'}
assert set(default_registries().models.names()) == expected
assert [m.name for m in get_models(['persistence','moving_average','random_forest','lstm','arima'])] == ['persistence','moving_average','random_forest','lstm','arima']
assert not ({'tensorflow','torch','chronos','xgboost','lightgbm','arch','shap'} & set(sys.modules))
"""
        result=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True,timeout=60)
        self.assertEqual(result.returncode,0,result.stderr)
