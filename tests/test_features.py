import unittest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from btc_forecast.features import FeatureBlock,asof_features,csv_feature_block,augment_dataset
from btc_forecast.technical import make_research_dataset
from btc_forecast.xgboost_model import fit_xgboost
from tests.fixtures import bars

class FeatureTests(unittest.TestCase):
    def test_causal_release_revision_and_staleness(self):
        origins=pd.date_range("2024-01-01",periods=5,tz="UTC")
        frame=pd.DataFrame({"observed_at":["2024-01-01","2024-01-02","2024-01-01","2024-01-02"],
                            "available_at":["2024-01-02 01:00Z","2024-01-03","2024-01-04","2024-01-05"],
                            "value":[1,2,100,3]})
        block=FeatureBlock("macro",frame,("value",),{},max_age_days=3,missing="zero")
        out=asof_features(origins,block)
        self.assertEqual(out.macro__value.tolist(),[0,2,2,3,0])
        self.assertEqual(out.macro__has_observation.tolist(),[0,1,1,1,0])
        pd.testing.assert_frame_equal(out.iloc[:3],asof_features(origins[:3],block))
        bad=frame.copy();bad.loc[0,"available_at"]="2023-12-31"
        with self.assertRaisesRegex(ValueError,"precede"):
            asof_features(origins,FeatureBlock("macro",bad,("value",),{}))

    def test_explicit_lag_and_model_schema(self):
        data=bars(200)
        ds=make_research_dataset(data,7)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"features.csv"
            pd.DataFrame({"observed_at":data.index,"score":np.arange(len(data))}).to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,"lag_days"):
                csv_feature_block("news",path,("score",))
            block=csv_feature_block("news",path,("score",),lag_days=2,max_age_days=4)
            aug=augment_dataset(ds,[block])
            self.assertEqual(aug.features["news__score"].iloc[-1],len(data)-2)
            self.assertIn("news__score",aug.feature_names)
            fitted=fit_xgboost(aug,aug.features.index[-1],7)
            self.assertEqual(fitted.feature_names,aug.feature_names)
            prediction=fitted.predict(aug.features.iloc[[-1]],aug.close.iloc[[-1]])
            self.assertEqual(len(prediction),1)
            with self.assertRaises(KeyError):
                fitted.predict(ds.features.iloc[[-1]],ds.close.iloc[[-1]])
