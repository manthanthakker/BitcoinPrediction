import unittest
import numpy as np
import pandas as pd
from btc_forecast.technical import make_research_dataset
from btc_forecast.garch_model import fit_garch,risk_metrics
from tests.fixtures import bars

def noisy_bars(n=240):
    rng=np.random.default_rng(42)
    ret=rng.normal(.001,.018,n)
    close=100*np.exp(np.cumsum(ret))
    data=bars(n)
    data["Close"]=close;data["Open"]=close*.999;data["High"]=close*1.01;data["Low"]=close*.99
    return data

class GARCHTests(unittest.TestCase):
    def test_actual_garch_and_causal_filter(self):
        data=noisy_bars()
        cutoff=data.index[179];origin=data.index[199]
        ds=make_research_dataset(data,7)
        left=fit_garch(data,cutoff,7)
        right=fit_garch(data.loc[:origin],cutoff,7)
        a=left.predict(ds.features.loc[[origin]],ds.close.loc[[origin]])
        b=right.predict(ds.features.loc[[origin]],ds.close.loc[[origin]])
        self.assertAlmostEqual(a.predicted_volatility.iloc[0],b.predicted_volatility.iloc[0],places=10)
        self.assertGreater(a.predicted_volatility.iloc[0],0)
        self.assertLess(a.lower.iloc[0],a.forecast.iloc[0])
        self.assertGreater(a.upper.iloc[0],a.forecast.iloc[0])
        self.assertIsNone(a.probability_up.iloc[0])
        one=fit_garch(data,cutoff,1).predict(ds.features.loc[[origin]],ds.close.loc[[origin]])
        self.assertGreater(a.predicted_volatility.iloc[0],one.predicted_volatility.iloc[0])
        a["actual"]=ds.labels.loc[origin,"target_close"]
        a["realized_volatility"]=ds.labels.loc[origin,"realized_volatility"]
        self.assertTrue(np.isfinite(list(risk_metrics(a).values())).all())
