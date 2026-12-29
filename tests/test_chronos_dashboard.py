import unittest
from btc_forecast.experiment_web import _training_chart

class TrainingChartTests(unittest.TestCase):
    def test_chart_and_no_training(self):
        record={"model":"lora","horizon":7,"cutoff":"2025-12-22","metadata":{
            "rank":4,"trainable_parameters":100,"total_parameters":1000,
            "training_log":[{"step":1,"loss":2.},{"step":2,"loss":1.5},{"step":2,"eval_loss":1.6}]}}
        html=_training_chart([record],"lora",7)
        self.assertIn("Training and validation loss",html)
        self.assertIn("<polyline",html)
        self.assertIn("100 / 1000",html)
        self.assertIn("No iterative training",_training_chart([record],"other",7))
