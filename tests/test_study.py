import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from btc_forecast.study.protocol import load_protocol,nested_folds,regimes,DAY,Fold,protocol_hash
from btc_forecast.study.evaluate import retrospective,score,forecast_fold,attach_actual,_seeds
from btc_forecast.study.ledger import issue,settle
from tests.fixtures import bars

def spec():
    p=load_protocol(Path(__file__).resolve().parents[1]/"examples/research_protocol.json")
    p.update(protocol_id="test-study",retrospective_origin_start="2023-05-01",retrospective_origin_end="2023-05-28",
             prospective_origin_start="2023-07-01",prospective_origins=28,outer_days=14,inner_days=7,
             minimum_train_days=180,bootstrap_repeats=100,horizons=[1],seeds=[42,101],lora_steps=2,
             lora_validation_days=30,candidates={m:["A","B"] if m!="persistence" else ["A"] for m in p["candidates"]},
             prospective_candidates={m:"A" for m in p["candidates"]})
    return p

def fake_runner(data,fold,model,group,h,seed,p,checkpoint,root):
    origins=fold.origins()
    prices=data.Close.loc[origins].to_numpy()
    ret=0. if model=="persistence" else (.001 if group=="B" else -.001)
    return pd.DataFrame(dict(model=model,model_version="test",horizon=h,seed=seed,group=group,
        origin=origins,target_date=origins+h*DAY,fit_cutoff=fold.cutoff,origin_close=prices,
        forecast=prices*np.exp(ret),probability_up=np.nan,lower=np.nan,upper=np.nan,interval_level=np.nan))

class ResearchStudyTests(unittest.TestCase):
    def test_protocol_purge(self):
        p=spec();p["horizons"]=[1,7]
        for h in p["horizons"]:
            for outer,inner in nested_folds(p,h):
                self.assertTrue(outer.cutoff<outer.start)
                self.assertTrue(all(i.end+h*DAY<=outer.cutoff and i.cutoff<i.start for i in inner))
        before=protocol_hash(p);p["fee_bps"]+=1
        self.assertNotEqual(before,protocol_hash(p))

    def test_causal_regimes_and_xgb(self):
        data=bars(450); changed=data.copy();fold=Fold(data.index[410],data.index[415],data.index[409])
        changed.loc[data.index[416]:,"Close"]*=1.1
        changed.loc[data.index[416]:,"High"]=changed.loc[data.index[416]:,"Close"]+1.
        changed.loc[data.index[416]:,"Open"]=changed.loc[data.index[416]:,"Close"]-.2
        changed.loc[data.index[416]:,"Low"]=changed.loc[data.index[416]:,"Close"]-1.
        pd.testing.assert_frame_equal(regimes(data).loc[:fold.end],regimes(changed).loc[:fold.end])
        p=spec()
        a=forecast_fold(data,fold,"xgboost","B",1,42,p,None,None)
        b=forecast_fold(changed,fold,"xgboost","B",1,42,p,None,None)
        np.testing.assert_array_equal(a.forecast,b.forecast)
        self.assertTrue((a.fit_cutoff<a.origin).all())

    def test_nested_matched_scoring(self):
        p=spec();data=bars(650)
        rows,selected,sensitivity=retrospective(data,p,None,None,fake_runner)
        self.assertEqual(len(rows),28*6)
        self.assertEqual(len(selected),8)
        self.assertTrue(sensitivity)
        result=score(rows,data,p)
        self.assertEqual(len(result["paired"]),3)
        self.assertTrue(all(not x["credible_improvement"] for x in result["paired"]))
        self.assertEqual(len(result["metrics"]),6)
        self.assertTrue(result["regimes"] and result["paper"] and result["failures"])
        with self.assertRaises(ValueError): score(rows.iloc[1:],data,p)
        with self.assertRaises(ValueError): score(rows,data,p,confirmatory=True)

    def test_prospective_receipts_and_no_backfill(self):
        p=spec();data=bars(650)
        with tempfile.TemporaryDirectory() as root:
            start=pd.Timestamp(p["prospective_origin_start"],tz="UTC")
            with self.assertRaises(ValueError):
                issue(data,p,None,None,root,runner=fake_runner,clock=lambda:start)
            for i in range(p["prospective_origins"]):
                origin=start+i*DAY
                clock=lambda:origin+DAY+pd.Timedelta(hours=1)
                path,sha=issue(data,p,None,None,root,runner=fake_runner,clock=clock)
                self.assertEqual(json.loads(path.read_text())["sha256"],sha)
                with self.assertRaises(FileExistsError):issue(data,p,None,None,root,runner=fake_runner,clock=clock)
            with self.assertRaises(ValueError): settle(data,p,root,clock=lambda:start+DAY)
            rows,tables=settle(data,p,root,clock=lambda:start+40*DAY)
            self.assertEqual(len(rows),28*6)
            self.assertTrue(all(x["confirmatory"] for x in tables["paired"]))
            self.assertEqual(tables["paper"],[])
            wrapper=json.loads(path.read_text());wrapper["payload"]["protocol_sha256"]="changed"
            path.write_text(json.dumps(wrapper))
            with self.assertRaises(ValueError): settle(data,p,root,clock=lambda:start+40*DAY)

    def test_study_dashboard(self):
        from fastapi.testclient import TestClient
        from btc_forecast.api import create_app
        from btc_forecast.study.__main__ import save_study
        from btc_forecast.data import write_cache,read_cache
        p=spec()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cache=root/"bars.csv";write_cache(bars(650),cache)
            data=read_cache(cache);rows,chosen,sensitivity=retrospective(data,p,None,None,fake_runner)
            tables=score(rows,data,p);tables.update(selections=chosen,sensitivity=sensitivity)
            result=save_study(p,data,cache,rows,tables,root/"experiments","fixture","retrospective")
            client=TestClient(create_app(root,experiment_dir=root/"experiments"))
            page=client.get("/experiments",params={"run_id":result.name,"horizon":1,"metric":"return_mae_bps"})
            self.assertEqual(page.status_code,200)
            for marker in ("Paired return MAE","Market regime analysis","Nested candidate selection",
                           "Validation feature sensitivity","Largest absolute return errors","Exploratory historical evaluation"):
                self.assertIn(marker,page.text)
