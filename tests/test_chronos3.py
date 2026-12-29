import unittest
import numpy as np
import pandas as pd
from btc_forecast.models.chronos3 import fit_chronos3,TRAINING_CUTOFF
from btc_forecast.technical import make_research_dataset
from tests.fixtures import bars
from tests.test_chronos2 import FakeChronos2

class Chronos3Tests(unittest.TestCase):
    def test_prior_to_pretraining_cutoff_rejected(self):
        b=bars(220)
        b.index=pd.date_range("2024-01-01",periods=len(b),tz="UTC")
        with self.assertRaisesRegex(ValueError,"pretraining cutoff"):
            fit_chronos3(b,b.index[-1],1,FakeChronos2())

    def test_causal_terminal_quantiles(self):
        b=bars(220)
        b.index=pd.date_range("2025-01-15",periods=len(b),tz="UTC")
        for h in [1,7]:
            ds=make_research_dataset(b,h)
            origin=ds.labels.index[-1]
            model=fit_chronos3(b,origin,h,FakeChronos2())
            rows=model.predict(ds.features.loc[[origin]],ds.close.loc[[origin]])
            self.assertEqual(model.metadata["pretraining_cutoff"],TRAINING_CUTOFF)
            self.assertEqual(rows.model.iloc[0],"chronos3")
            self.assertIn("Chronos-3",rows.uncertainty_method.iloc[0])
            self.assertAlmostEqual(rows.forecast.iloc[0],rows.origin_close.iloc[0]*np.exp(.01))
