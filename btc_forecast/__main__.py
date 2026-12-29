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
    args = parser.parse_args()
    if args.command == "ingest":
        write_cache(download_btc(args.start, args.end), args.cache)
    frame = read_cache(args.cache)
    if args.command in ("ingest","validate"):
        print(f"Validated {len(frame)} daily bars: {frame.index[0]} through {frame.index[-1]}")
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
