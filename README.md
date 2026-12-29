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

## Local read-only API

Run a new backtest after changing model versions/options. The latest forecast has
a UTC origin bar label, next-day target, generation timestamp, USD estimate and
algorithm/configuration version. Run the forecast command with matching model
options and the same cache:

```sh
python -m btc_forecast forecast --cache .cache/btc.csv --out artifacts/run
BTC_ARTIFACT_DIR=artifacts/run uvicorn btc_forecast.api:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/forecast/persistence
```

An empirical 90% absolute-error band uses only settled same-version walk-forward
residuals (minimum 20). Insufficient history yields null bounds. This is not a
guaranteed confidence interval; Bitcoin regimes change. The API serves a cached
artifact and reports the forecast's timestamp rather than implying real-time data.
No training occurs during HTTP requests. Do not expose publicly without authentication,
rate limits and a production review.

## Dashboard

After running backtest and forecast, open http://127.0.0.1:8000/ in your browser.
The local dashboard shows actual vs predicted USD prices, absolute-error history,
the common-date leaderboard and the latest forecast's empirical uncertainty band.
Use the model links to switch views. It uses local HTML/SVG only.

## Paper-only simulation

```sh
python -m btc_forecast paper --out artifacts/run --model random_forest --starting-cash 10000 --fee-bps 10 --slippage-bps 5
```

This offline illustration selects cash or a hypothetical unlevered long position
based on the forecast known at origin close. It enters at the next UTC day's
open and exits at close; both sides include configurable fee and slippage.
The benchmark enters at the first open, holds through the last close and
uses the same per-side costs. Both require consecutive target dates. Outputs
include daily equity curves, returns, transaction count and daily drawdown.
These are simulated fills with simplified costs; actual spreads, taxes,
liquidity and intraday risks are omitted. No broker, credentials, orders or
live trading are implemented.
