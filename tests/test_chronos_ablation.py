import unittest
import numpy as np
import pandas as pd
from tests.fixtures import bars
from btc_forecast.technical import make_research_dataset,ResearchDataset,feature_frame
from btc_forecast.registry import FitContext
from btc_forecast.models.chronos2_ablation import ablation_inputs,B,C
from btc_forecast.chronos_windows import build_windows

class ChronosAblationTests(unittest.TestCase):
    def test_matched_windows_and_causal_columns(self):
        frame=bars(600)
        for h in [1,7]:
            ds=make_research_dataset(frame,h)
            f=ds.features.assign(chain__lag=ds.features.log_return_7.shift(3)).dropna()
            ds=ResearchDataset(f,ds.labels.loc[ds.labels.index.intersection(f.index)],ds.close.loc[f.index])
            context=FitContext(frame,ds,frame.index[-10],h)
            results=[]
            for group,ext in [("A",()),("B",()),("C",()),("D",("chain__lag",))]:
                b,c=ablation_inputs(context,group,ext)
                w=build_windows(b,context.cutoff,h,covariates=c)
                results.append(w)
                if c is not None:
                    self.assertTrue(np.isnan(next(iter(w.train[-1]["past_covariates"].values()))[-h:]).all())
            for result in results[1:]:
                self.assertTrue(result.train_origins.equals(results[0].train_origins))
                self.assertTrue(result.validation_origins.equals(results[0].validation_origins))
            self.assertEqual(list(ablation_inputs(context,"B")[1]),list(B))
            self.assertEqual(list(ablation_inputs(context,"C")[1]),list(C))
    def test_causal_features_unchanged_by_future_bars(self):
        frame=bars(220);cut=frame.index[-20]
        np.testing.assert_allclose(feature_frame(frame).loc[:cut],feature_frame(frame.loc[:cut]))
