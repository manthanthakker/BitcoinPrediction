# BitcoinPrediction

Offline-first Bitcoin forecasting research. No live trading, broker connection, or financial advice. Historical notebooks and scripts remain for reference: their known leakage, horizon and scaling issues make their old results unsuitable for comparison.

## Environment

Python 3.12 on Linux (CPU TensorFlow). Create an isolated environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -v
```

The direct dependency versions are pinned; tests use synthetic daily data and do not call Yahoo Finance. CI runs the offline suite. Seeds and single-thread deterministic TensorFlow settings are applied in training; bit-for-bit equality across platforms is not guaranteed.

## Validate and backtest

```sh
python -m btc_forecast ingest --start 2022-01-01 --end 2023-01-01 --cache .cache/btc.csv
python -m btc_forecast validate --cache .cache/btc.csv
python -m btc_forecast backtest --cache .cache/btc.csv --out artifacts/run --max-origins 10
```

Use a previously cached CSV for an entirely offline run. The end date is exclusive; incomplete current UTC day is excluded. CSV stores UTC daily OHLCV. Missing, duplicate and invalid bars are rejected rather than imputed. The data provider may be unavailable or return incomplete data.

The maintained pipeline fits all selected models only on bars known at the forecast origin. It evaluates the next UTC day's close on shared dates using expanding windows, USD MAE/RMSE and directional accuracy (ties are their own class). Persistence and moving-average baselines provide a sanity check. RF predicts a return, ARIMA uses log prices, and LSTM uses chronological sequences and train-only normalization. Deep-model refitting is slow; select lighter models with `--models persistence moving_average random_forest arima` for an exploratory run. No results imply profitability.

Artifacts: `predictions.csv` (one row per model and target date), `metrics.csv` (same dates for each model). Model version labels identify algorithm revisions. 
