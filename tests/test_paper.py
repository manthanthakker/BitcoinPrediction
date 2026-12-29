import unittest
import tempfile
import subprocess
import sys
import json
from pathlib import Path
import pandas as pd
from btc_forecast.paper import simulate
class PaperTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"model":["test"]*2,"origin":["2022-01-01","2022-01-02"],
            "target_date":["2022-01-02","2022-01-03"],"origin_close":[100.,110.],
            "actual_open":[100.,110.],"actual":[110.,99.],"forecast":[120.,90.]})
    def test_no_cost(self):
        curve,summary=simulate(self.fixture(),"test",1000,0,0)
        self.assertAlmostEqual(summary["strategy_return"],.1)
        self.assertAlmostEqual(summary["buy_hold_return"],-.01)
        self.assertEqual(summary["paper_transactions"],2)
        self.assertEqual(list(curve.long),[True,False])
    def test_costs_and_causality(self):
        df=self.fixture()
        _,summary=simulate(df,"test",1000,10,5)
        self.assertLess(summary["strategy_return"],.1)
        # Next open/actual are not consulted to choose signal.
        curve,_=simulate(df.assign(actual_open=[101.,120.]),"test",1000,10,5)
        self.assertEqual(list(curve.long),[True,False])
        with self.assertRaises(ValueError): simulate(df.assign(target_date=["2022-01-02","2022-01-04"]),"test")
        with self.assertRaises(ValueError): simulate(df,"test",fee_bps=-1)

    def test_paper_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.fixture().to_csv(root/"predictions.csv",index=False)
            subprocess.run([sys.executable,"-B","-m","btc_forecast","paper","--out",temp,
                            "--model","test","--fee-bps","0","--slippage-bps","0"],
                            check=True,capture_output=True)
            self.assertAlmostEqual(json.loads((root/"paper_summary.json").read_text())["strategy_return"],.1)
            self.assertEqual(len(pd.read_csv(root/"paper_curve.csv")),2)
