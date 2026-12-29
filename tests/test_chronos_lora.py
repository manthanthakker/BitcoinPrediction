import unittest
from unittest.mock import patch
from btc_forecast.models.chronos2_lora import Chronos2LoRAAdapter,fit_chronos2_lora,RANK,SEED
from btc_forecast.registry import FitContext
from btc_forecast.technical import make_research_dataset
from tests.fixtures import bars

class LoRAAdapterTests(unittest.TestCase):
    def test_requires_explicit_private_output_and_passes_cutoff(self):
        data=bars(220);ds=make_research_dataset(data,7);ctx=FitContext(data,ds,data.index[-1],7)
        adapter=Chronos2LoRAAdapter("chronos2_lora",False)
        with self.assertRaisesRegex(ValueError,"private"):
            adapter.fit_batch(ctx,{})
        with patch("btc_forecast.models.chronos2_lora.fit_chronos2_lora") as fit:
            adapter.fit_batch(ctx,{"output_root":".cache/test","steps":2})
            fit.assert_called_once_with(data,ctx.cutoff,7,output_root=".cache/test",steps=2)
        self.assertEqual(RANK,4);self.assertEqual(SEED,42)
    def test_bad_options_fail_before_optional_import(self):
        with self.assertRaisesRegex(ValueError,"hyperparameters"):
            fit_chronos2_lora(None,None,1,".cache/test",steps=0)
