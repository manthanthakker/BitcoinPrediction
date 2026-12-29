import argparse
from .data import download_btc, read_cache, write_cache

def main():
    parser = argparse.ArgumentParser(description="Bitcoin research data toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Download and validate BTC-USD daily bars")
    ingest.add_argument("--start", required=True)
    ingest.add_argument("--end", required=True, help="Exclusive UTC date")
    ingest.add_argument("--cache", required=True)
    check = sub.add_parser("validate", help="Check a cached CSV offline")
    check.add_argument("--cache", required=True)
    args = parser.parse_args()
    if args.command == "ingest":
        write_cache(download_btc(args.start, args.end), args.cache)
    frame = read_cache(args.cache)
    print(f"Validated {len(frame)} daily bars: {frame.index[0]} through {frame.index[-1]}")

if __name__ == "__main__":
    main()
