import unittest
import numpy as np
from btc_forecast.chronos_model import fit_chronos,REVISION,CONTEXT
from btc_forecast.technical import make_research_dataset
from tests.fixtures import bars
class FakeBackend:
    def quantiles(self,contexts,horizon):
        self.seen=[c.copy() for c in contexts]
        return np.array([[[c[-1]*.95,c[-1],c[-1]*1.05]]*horizon for c in contexts])
class ChronosTests(unittest.TestCase):
    def test_mock_shape_and_no_future_context(self):
        data=bars(600);backend=FakeBackend()
        ds=make_research_dataset(data,7);origin=data.index[550]
        model=fit_chronos(data,origin,7,backend)
        out=model.predict(ds.features.loc[[origin]],ds.close.loc[[origin]]).iloc[0]
        self.assertEqual(len(backend.seen[0]),CONTEXT)
        self.assertEqual(backend.seen[0][-1],data.Close.loc[origin])
        self.assertEqual(out.forecast,data.Close.loc[origin])
        self.assertEqual(out.interval_level,.8)
        self.assertIsNone(out.probability_up)
        self.assertEqual(model.metadata["revision"],REVISION)
    def test_reject_bad_quantiles(self):
        class Invalid:
            def quantiles(self,*args): return np.zeros((1,1,3))
        data=bars(100);ds=make_research_dataset(data,1)
        model=fit_chronos(data,data.index[-1],1,Invalid())
        with self.assertRaises(ValueError):
            model.predict(ds.features.iloc[[-1]],ds.close.iloc[[-1]])
