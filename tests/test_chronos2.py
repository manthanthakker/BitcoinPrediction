import unittest
import numpy as np
import pandas as pd
from btc_forecast.models.chronos2 import fit_chronos2,horizon_returns,CONTEXT,REVISION
from btc_forecast.technical import make_research_dataset
from tests.fixtures import bars

class FakeChronos2:
    def __init__(self): self.contexts=[]
    def quantiles(self,contexts,horizon):
        self.contexts.extend(contexts)
        return np.tile([-.1,.01,.1],(len(contexts),horizon,1))

class Chronos2Tests(unittest.TestCase):
    def test_causal_return_quantiles_and_shapes(self):
        b=bars(220)
        for h in [1,7]:
            ds=make_research_dataset(b,h)
            origins=ds.labels.index[-5:]
            fake=FakeChronos2();model=fit_chronos2(b,origins[0],h,fake)
            pred=model.predict(ds.features.loc[origins],ds.close.loc[origins])
            self.assertTrue((pred.target_date-pred.origin).eq(pd.Timedelta(days=h)).all())
            self.assertTrue(np.allclose(pred.forecast,pred.origin_close*np.exp(.01)))
            for origin,ctx in zip(origins,fake.contexts):
                np.testing.assert_allclose(ctx,horizon_returns(b.loc[:origin],h).iloc[-CONTEXT:])
            self.assertEqual(model.metadata["revision"],REVISION)
            self.assertTrue(pred.probability_up.isna().all())
            self.assertTrue((pred.lower<=pred.forecast).all())
