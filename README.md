# BitcoinPrediction

Research prototype for daily BTC-USD forecasts. Historical notebooks and legacy scripts remain for reference; they contain known evaluation issues and are not the maintained pipeline. No live trading or financial advice.

## Story 1: validated market data

Python 3.12 on Linux CPU. Install the tested model dependencies: `python -m pip install -r requirements.txt`.

```sh
python -m btc_forecast ingest --start 2022-01-01 --end 2023-01-01 --cache .cache/btc.csv
python -m btc_forecast validate --cache .cache/btc.csv
python -m unittest discover -v
```

The end date is exclusive; incomplete current UTC day is excluded. CSV cache uses UTC daily OHLCV. Missing/duplicate/invalid bars are rejected rather than imputed.

Run comparable one-day walk-forward predictions using the cached data:

```sh
python -m btc_forecast backtest --cache .cache/btc.csv --out artifacts/run --max-origins 10
```

All selected models share the same target timestamps and USD error units; forecasts are research only, not evidence of profitability.
