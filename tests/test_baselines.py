import unittest
from btc_forecast.baselines import Persistence,MovingAverage
from tests.fixtures import bars
class BaselineTests(unittest.TestCase):
    def test_baselines(self):
        data=bars(20)
        self.assertEqual(Persistence().forecast(data),data.Close.iloc[-1])
        self.assertEqual(MovingAverage(5).forecast(data),data.Close.iloc[-5:].mean())
        with self.assertRaises(ValueError): MovingAverage(30).forecast(data)
