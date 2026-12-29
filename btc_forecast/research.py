"""Advanced multi-horizon research CLI; original btc_forecast CLI stays intact."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import tempfile
import pandas as pd
from .data import read_cache
from .technical import make_research_dataset,HORIZONS
from .models.xgboost import fit_xgboost

def fit_model(name,dataset,as_of,horizon,bars=None):
    if name=="xgboost": return fit_xgboost(dataset,as_of,horizon)
    if name=="lightgbm":
        from .models.lightgbm import fit_lightgbm
        return fit_lightgbm(dataset,as_of,horizon)
    if name=="garch":
        from .models.garch import fit_garch
        if bars is None: raise ValueError("GARCH needs validated bars")
        return fit_garch(bars,as_of,horizon)
    if name=="chronos3":
        from .models.chronos3 import fit_chronos3
        if bars is None: raise ValueError("Chronos-3 needs validated bars")
        return fit_chronos3(bars,as_of,horizon)
    if name=="chronos2":
        from .models.chronos2 import fit_chronos2
        if bars is None: raise ValueError("Chronos-2 needs validated bars")
        return fit_chronos2(bars,as_of,horizon)
    if name=="chronos":
        from .models.chronos import fit_chronos
        if bars is None: raise ValueError("Chronos needs validated bars")
        return fit_chronos(bars,as_of,horizon)
    raise ValueError(f"Unknown research model: {name}")

def save_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".research-",suffix=".json")
    try:
        with os.fdopen(fd,"w") as handle: json.dump(payload,handle,indent=2,allow_nan=False,default=lambda x:x.isoformat())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def latest_research_forecasts(bars,models,horizons):
    records=[]
    as_of=bars.index[-1]
    for horizon in horizons:
        dataset=make_research_dataset(bars,horizon)
        latest=dataset.features.iloc[[-1]]
        for name in models:
            fitted=fit_model(name,dataset,as_of,horizon,bars)
            row=fitted.predict(latest,dataset.close.loc[latest.index]).iloc[0].to_dict()
            row["generated_at"]=datetime.now(timezone.utc).isoformat()
            row["training"]=fitted.metadata
            if name=="lightgbm":
                from .models.lightgbm import explain_lightgbm
                row["explanation"]=explain_lightgbm(fitted,latest)
            records.append(row)
    return {"forecasts":records,"notice":"Research only; no financial advice or guaranteed coverage"}

def main():
    parser=argparse.ArgumentParser(description="Multi-horizon Bitcoin research")
    sub=parser.add_subparsers(dest="command",required=True)
    forecast=sub.add_parser("forecast",help="Fit historical models and publish current research estimates")
    forecast.add_argument("--cache",required=True)
    forecast.add_argument("--out",required=True)
    forecast.add_argument("--models",nargs="+",choices=["xgboost","lightgbm","garch","chronos","chronos2","chronos3"],default=["xgboost","lightgbm","garch"])
    forecast.add_argument("--horizons",nargs="+",type=int,choices=HORIZONS,default=[1,7])
    benchmark=sub.add_parser("benchmark",help="Frozen latest-12-month historical holdout")
    from .benchmark import MODELS
    benchmark.add_argument("--cache",required=True)
    benchmark.add_argument("--out",required=True)
    benchmark.add_argument("--source",required=True,help="Explicit cache provenance, e.g. Yahoo Finance BTC-USD")
    benchmark.add_argument("--models",nargs="+",choices=MODELS,default=[m for m in MODELS if m!="chronos"])
    benchmark.add_argument("--horizons",nargs="+",type=int,choices=HORIZONS,default=[1,7])
    benchmark.add_argument("--holdout-months",type=int,default=12)
    benchmark.add_argument("--fee-bps",type=float,default=10.)
    benchmark.add_argument("--slippage-bps",type=float,default=5.)
    sub.add_parser("prepare-chronos3",help="Explicitly cache the pinned Chronos-3 Mini checkpoint")
    sub.add_parser("prepare-chronos2",help="Explicitly cache the pinned synthetic-only Chronos-2 model")
    sub.add_parser("prepare-chronos",help="Explicitly download the pinned public CPU model into local cache")
    args=parser.parse_args()
    if args.command=="prepare-chronos3":
        from .models.chronos3 import LocalChronos3,REVISION
        model=LocalChronos3(download=True)
        print(f"Downloaded/loaded pinned checkpoint {REVISION} in {model.load_seconds:.2f}s")
        return
    if args.command=="prepare-chronos2":
        from .models.chronos2 import LocalChronos2,REVISION
        model=LocalChronos2(download=True)
        print(f"Downloaded/loaded pinned checkpoint {REVISION} in {model.load_seconds:.2f}s")
        return
    if args.command=="prepare-chronos":
        from .models.chronos import LocalChronos,REVISION
        model=LocalChronos(download=True)
        print(f"Downloaded/loaded pinned checkpoint {REVISION} in {model.load_seconds:.2f}s")
        return
    bars=read_cache(args.cache)
    if args.command=="benchmark":
        from .benchmark import save_benchmark
        report=save_benchmark(bars,args.cache,args.out,args.models,args.horizons,args.source,args.holdout_months,args.fee_bps,args.slippage_bps)
        print(pd.DataFrame([{k:v for k,v in row.items() if k!="calibration_bins"} for row in report["metrics"]]).to_string(index=False))
        print(f"Holdout {report['holdout_target_start']} through {report['holdout_target_end']} ({report['holdout_days']} days)")
        return
    payload=latest_research_forecasts(bars,args.models,args.horizons)
    save_json(Path(args.out)/"research_forecasts.json",payload)
    print(f"Published {len(payload['forecasts'])} research forecasts")

if __name__=="__main__": main()
