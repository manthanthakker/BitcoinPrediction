import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from btc_forecast.models.chronos2 import fit_chronos2
from btc_forecast.models.chronos2_lora import Chronos2MultivariateAdapter
from btc_forecast.registry import FitContext
from btc_forecast.technical import make_research_dataset
from tests.fixtures import bars
from tests.test_chronos2 import FakeChronos2

class MultivariateTests(unittest.TestCase):
    def test_only_namespaced_asof_context(self):
        b=bars(220);ds=make_research_dataset(b,7);origin=ds.labels.index[-1]
        cov=pd.DataFrame({"chain__tx":np.arange(len(b))},index=b.index)
        fitted=fit_chronos2(b,origin,7,FakeChronos2());fitted.covariates=cov
        item=fitted.contexts([origin])[0]
        self.assertNotIn("future_covariates",item)
        self.assertEqual(item["past_covariates"]["chain__tx"][-1],cov.loc[origin,"chain__tx"])
        self.assertEqual(len(item["target"]),len(item["past_covariates"]["chain__tx"]))
        adapter=Chronos2MultivariateAdapter("chronos2_lora_multivariate",True)
        ctx=FitContext(b,ds,origin,7)
        with self.assertRaisesRegex(ValueError,"namespaced"):
            adapter.fit_batch(ctx,{"covariate_columns":["target_close"],"output_root":".cache"})
