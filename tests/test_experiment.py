import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from btc_forecast.data import write_cache
from btc_forecast.registry import default_registries, ModelAdapter
from btc_forecast.experiment import run_experiment, save_run, read_run, list_runs
from tests.fixtures import bars


class ExperimentTests(unittest.TestCase):
    def config(self,root):
        cache=Path(root)/"bars.csv"
        write_cache(bars(210),cache)
        return {"experiment_id":"offline-smoke","data":{"name":"fixture","provider":"csv",
                "options":{"path":str(cache),"source":"synthetic fixture"}},
                "models":[{"id":"baseline","adapter":"persistence"}],
                "horizons":[1,7],"holdout_months":1,"prospective":True}

    def test_plugin_registry_walk_forward_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=self.config(tmp)
            registry=default_registries()
            self.assertEqual(len(registry.models.names()),10)
            cutoffs=[]
            origins=[]
            class Fitted:
                metadata={"version":"fixture"}
            def fit(ctx,options):
                self.assertEqual(ctx.bars.index[-1],ctx.cutoff)
                self.assertLessEqual(ctx.dataset.labels.target_date.max(),ctx.cutoff)
                cutoffs.append(ctx.cutoff)
                return Fitted()
            def predict(fitted,ctx):
                self.assertTrue(ctx.dataset.labels.empty)
                self.assertEqual(ctx.bars.index[-1],ctx.cutoff)
                self.assertEqual(ctx.dataset.features.index[-1],ctx.cutoff)
                origins.append(ctx.cutoff)
                return pd.DataFrame({"forecast":[ctx.bars.Close.iloc[-1]],"model_version":["fixture-1"]})
            registry.models.add("custom",ModelAdapter(fit,predict))
            registry.scorers.add("custom-score",lambda rows,bars,context:{"metrics":{"custom_error":float(abs(rows.forecast-rows.actual).mean())}})
            config["models"].append({"id":"custom","adapter":"custom"})
            config["scorers"]=["forecast","paper","custom-score"]
            config["refit_every_days"]=14
            report,tables=run_experiment(config,registry)
            self.assertEqual(len(tables["predictions"]),4*report["holdout_days"])
            self.assertEqual(len(tables["prospective"]),4)
            self.assertEqual(len(tables["metrics"]),8)
            self.assertTrue(tables["prospective"].target_date.min()>pd.Timestamp(report["data_end"]))
            self.assertGreater(len(cutoffs),4)
            self.assertTrue(all(tables["predictions"].target_date>tables["predictions"].fit_cutoff))
            root=Path(tmp)/"runs";saved=save_run(root,report,tables)
            manifest,loaded=read_run(saved)
            self.assertEqual(manifest["schema_version"],1)
            self.assertEqual(len(loaded["predictions"]),len(tables["predictions"]))
            self.assertEqual(len(list_runs(root)),1)
            self.assertEqual(loaded["metrics"][1]["scorer"],"custom-score")
            self.assertTrue(any(x["nominal_interval_level"] is None for x in loaded["metrics"] if x["scorer"]=="forecast"))
            (saved/"predictions.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"checksum"): read_run(saved)

    def test_price_news_ablation_real_boosted_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=self.config(tmp)
            data=bars(210)
            path=Path(tmp)/"news.csv"
            pd.DataFrame({"observed_at":data.index,"available_at":data.index+pd.Timedelta(days=1),
                          "score":np.sin(np.arange(len(data)))}).to_csv(path,index=False)
            config["feature_sets"]={"price":[],"news":[{"provider":"csv","options":{
                "name":"news","path":str(path),"fields":["score"],"max_age_days":2}}]}
            config["models"]=[{"id":"price_xgb","adapter":"xgboost","features":"price"},
                              {"id":"news_xgb","adapter":"xgboost","features":"news"}]
            config["horizons"]=[1]
            report,tables=run_experiment(config)
            self.assertIn("news__score",next(t for t in tables["training"] if t["model"]=="news_xgb")["feature_names"])
            self.assertEqual(len(report["feature_provenance"]["news"]),1)
            self.assertEqual(tables["predictions"].groupby("model").target_date.nunique().tolist(),[report["holdout_days"]]*2)
            self.assertEqual(len(tables["prospective"]),2)
            config["models"][1]["adapter"]="persistence"
            with self.assertRaisesRegex(ValueError,"does not consume"):
                run_experiment(config)
