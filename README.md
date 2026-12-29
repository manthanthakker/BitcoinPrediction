# BitcoinPrediction

Research prototype for daily BTC-USD forecasts. Historical notebooks and legacy scripts remain for reference; they contain known evaluation issues and are not the maintained pipeline. No live trading or financial advice.

## Story 1: validated market data

Python 3.11/3.12; dependencies NumPy, pandas, yfinance. A pinned requirements file will follow.

```sh
python -m btc_forecast ingest --start 2022-01-01 --end 2023-01-01 --cache .cache/btc.csv
python -m btc_forecast validate --cache .cache/btc.csv
python -m unittest discover -v
```

The end date is exclusive; incomplete current UTC day is excluded. CSV cache uses UTC daily OHLCV. Missing/duplicate/invalid bars are rejected rather than imputed.
