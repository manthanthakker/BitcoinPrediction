import tempfile
from pathlib import Path
from unittest import TestCase
from fastapi.testclient import TestClient
from btc_forecast.api import create_app
from btc_forecast.experiment import run_experiment,save_run
from btc_forecast.data import write_cache
from tests.fixtures import bars


class ExperimentWebTests(TestCase):
    def test_dashboard_standard_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);runs=root/"experiments";cache=root/"bars.csv"
            write_cache(bars(200),cache)
            client=TestClient(create_app(root,experiment_dir=runs))
            self.assertIn("No completed experiment runs",client.get("/experiments").text)
            def run(name):
                config={"experiment_id":"smoke","data":{"name":name,"provider":"csv","options":{
                    "path":str(cache),"source":"fixture"}},"models":[{"id":"p","adapter":"persistence"},
                    {"id":"ma","adapter":"moving_average"}],"horizons":[1,7],"holdout_months":1}
                report,tables=run_experiment(config)
                return save_run(runs,report,tables)
            one=run("Fixture A");two=run("Fixture B")
            self.assertEqual(len(client.get("/experiments/runs").json()["runs"]),2)
            page=client.get("/experiments",params={"dataset":"Fixture B","run_id":two.name,"horizon":7,"model":"ma","metric":"directional_accuracy"})
            self.assertEqual(page.status_code,200)
            self.assertIn("Fixture B",page.text)
            self.assertIn("Actual vs predicted · ma · 7 days",page.text)
            self.assertIn("<polyline",page.text)
            self.assertIn("Prospective forecast",page.text)
            self.assertIn("directional_accuracy",page.text)
            api=client.get(f"/experiments/runs/{two.name}/predictions",params={"model":"ma","horizon":7})
            self.assertEqual(api.status_code,200)
            self.assertTrue(all(row["model"]=="ma" and row["horizon"]==7 for row in api.json()["predictions"]))
            self.assertEqual(client.get("/experiments/runs/unknown").status_code,404)
            (one/"metrics.json").write_text("corrupted")
            self.assertEqual(client.get("/experiments").status_code,503)
