import argparse
from pathlib import Path
from .data import download_btc, read_cache, write_cache

def main():
    parser = argparse.ArgumentParser(description="Bitcoin daily forecast research toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Download and validate BTC-USD daily bars")
    ingest.add_argument("--start", required=True)
    ingest.add_argument("--end", required=True, help="Exclusive UTC date")
    ingest.add_argument("--cache", required=True)
    check = sub.add_parser("validate", help="Check a cached CSV offline")
    check.add_argument("--cache", required=True)
    backtest=sub.add_parser("backtest",help="Run comparable one-day expanding-window forecasts")
    backtest.add_argument("--cache",required=True)
    backtest.add_argument("--out",required=True)
    backtest.add_argument("--models",nargs="+",default=["persistence","moving_average","random_forest","lstm","arima"])
    backtest.add_argument("--min-train",type=int,default=60)
    backtest.add_argument("--max-origins",type=int,default=30)
    backtest.add_argument("--epochs",type=int,default=3)
    future=sub.add_parser("forecast",help="Publish next-day point forecast and uncertainty artifact")
    future.add_argument("--cache",required=True)
    future.add_argument("--out",required=True,help="Folder containing predictions.csv")
    future.add_argument("--models",nargs="+",default=["persistence","moving_average","random_forest","lstm","arima"])
    future.add_argument("--epochs",type=int,default=3)
    paper=sub.add_parser("paper",help="Offline hypothetical cash-only simulation")
    paper.add_argument("--out",required=True,help="Folder containing predictions.csv")
    paper.add_argument("--model",required=True)
    paper.add_argument("--starting-cash",type=float,default=10000.)
    paper.add_argument("--fee-bps",type=float,default=10.)
    paper.add_argument("--slippage-bps",type=float,default=5.)
    paper.add_argument("--threshold-bps",type=float,default=0.)
    args = parser.parse_args()
    if args.command=="paper":
        import json
        import pandas as pd
        from .paper import simulate
        out=Path(args.out)
        curve,summary=simulate(pd.read_csv(out/"predictions.csv"),args.model,args.starting_cash,
                               args.fee_bps,args.slippage_bps,args.threshold_bps)
        curve.to_csv(out/"paper_curve.csv",index=False)
        (out/"paper_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        print(json.dumps(summary,indent=2))
        return
    if args.command == "ingest":
        write_cache(download_btc(args.start, args.end), args.cache)
    frame = read_cache(args.cache)
    if args.command in ("ingest","validate"):
        print(f"Validated {len(frame)} daily bars: {frame.index[0]} through {frame.index[-1]}")
    elif args.command=="forecast":
        import pandas as pd
        from .models import get_models
        from .forecast import publish_forecasts
        out=Path(args.out)
        predictions=pd.read_csv(out/"predictions.csv")
        records=publish_forecasts(frame,get_models(args.models,args.epochs),predictions,out/"forecast.json")
        print(f"Published {len(records)} forecasts to {out/'forecast.json'}")
    else:
        from .models import get_models
        from .backtest import walk_forward,metrics
        result=walk_forward(frame,get_models(args.models,args.epochs),args.min_train,args.max_origins)
        out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
        result.to_csv(out/"predictions.csv",index=False)
        report=metrics(result)
        report.to_csv(out/"metrics.csv",index=False)
        print(report.to_string(index=False))

if __name__ == "__main__":
    main()
