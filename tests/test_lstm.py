import unittest
import importlib.util
import numpy as np
from btc_forecast.lstm import training_sequences,LSTMForecaster
from tests.fixtures import bars
class LSTMTests(unittest.TestCase):
    def test_sequence_shape_and_train_only_scaler(self):
        train=np.arange(1,11,dtype=float)
        x,y,scaler=training_sequences(train,3)
        self.assertEqual(x.shape,(7,3,1))
        self.assertEqual(y.shape,(7,1))
        self.assertEqual(scaler.data_max_[0],10)
        self.assertGreater(scaler.transform([[100]])[0,0],1)
        np.testing.assert_allclose(scaler.inverse_transform(y).ravel(),train[3:])
    @unittest.skipUnless(importlib.util.find_spec("tensorflow"),"TensorFlow optional in lightweight tests")
    def test_fit_forecast(self):
        model=LSTMForecaster(lookback=4,epochs=1,units=4)
        pred=model.forecast(bars(40))
        self.assertTrue(np.isfinite(pred) and pred>0)
