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

## Causal multi-horizon technical features

`btc_forecast.technical.feature_frame` calculates 1/3/7/14/30-day lagged log returns,
moving-average ratios, trailing volatility, volume changes, RSI, MACD, ATR and
range/body ratios from completed UTC daily bars. Warm-up rows are dropped, never
backfilled. `make_research_dataset(bars, horizon=1|7)` returns separate feature and
label tables, explicit origin and target dates, target close/log return/direction,
next-open price, and realized horizon volatility. Seven-day targets overlap:
purge by target date when splitting training, tuning, calibration and holdouts.
The original one-day CLI is unchanged.

## XGBoost 1- and 7-day research forecasts

```sh
python -m btc_forecast.research forecast --cache .cache/btc.csv --out artifacts/run --models xgboost --horizons 1 7
BTC_ARTIFACT_DIR=artifacts/run uvicorn btc_forecast.api:app --host 127.0.0.1 --port 8000
```

Open `/research` for the model table or `/research/forecasts` for JSON. The
original API/dashboard are unchanged. XGBoost regression estimates log returns
and converts them to USD; classification estimates positive-return probability.
Small complexity grids tune on an earlier chronological validation phase.
A separate later historical calibration phase fits Platt scaling (if both
classes are present) and a nominal empirical 90% absolute-log-error interval.
No fitted label crosses a split boundary, and no label after the forecast
origin is available. Probability calibration and interval coverage are not
guaranteed out of sample; model outputs are not trading recommendations.

## LightGBM and model explanations

Use `--models xgboost lightgbm --horizons 1 7` in the research CLI to compare
models on identical features/origins. LightGBM uses the same purged historical
train/tune/calibration partitions and small complexity grid. Its artifact
contains relative gain importance and a local TreeSHAP decomposition of the
regressor's predicted log return. The top eight contributions are shown on the
dashboard; they explain model output, not market causality. Correlated features
can shift attribution between indicators. Classification probabilities are
calibrated separately rather than inferred from a price estimate.

## GARCH volatility and risk ranges

Add `garch` to the research model list for 1- and 7-day GARCH(1,1)
forecasts on daily percent log returns. Parameters use only data through the
fit cutoff; subsequent origin forecasts filter only known history with the
fixed parameters. Summed conditional daily variances yield horizon log-return
volatility. A zero-mean normal scenario produces a nominal 90% USD risk range
around persistence. This is not a direction classifier, so up probability is
unavailable. Heavy tails, nonstationarity, and convergence failures may
invalidate these assumptions. `risk_metrics` evaluates realized-volatility
MAE/RMSE and empirical interval coverage. Failed fits stop rather than silently
return fabricated forecasts.

## Optional local Amazon Chronos-Bolt (CPU only)

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-chronos.txt
python -m btc_forecast.research prepare-chronos
python -m btc_forecast.research forecast --cache .cache/btc.csv --out artifacts/run --models chronos --horizons 1 7
```

Uses Amazon's 9M-parameter `amazon/chronos-bolt-tiny` immutable revision
`f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f`, verified via model-revision API
to have existed November 28, 2024 ([model card](https://huggingface.co/amazon/chronos-bolt-tiny/tree/f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f)).
No exact training-data cutoff or BTC-specific exclusion is established by the
public model card. Pre-revision dates may overlap pretraining; post-revision
dates are temporally preferable for holdout comparison but corpus exclusion is
not proven. No training on the evaluated data; the wrapper passes only up to 512
completed closes through each origin. Q10/median/Q90 use trained quantiles, a
nominal 80% interval (not directly comparable to 90% bands without labeling).
No calibrated up probability is claimed. Local runtime and model-load seconds
are recorded, with no cloud inference charges or credentials. The explicit
preparation command fetches public safetensor weights; regular forecasts use
cached files only and fail cleanly if absent. CI tests a mock backend offline;
real-checkpoint smoke tests are separate.

## Reproducible latest-12-month historical benchmark

```sh
# Explicitly download completed daily data; never publish raw vendor data.
python -m btc_forecast ingest --start 2020-01-01 --end 2026-12-29 --cache .cache/btc.csv
# Requires optional cached Chronos weights only if chronos is selected.
python -m btc_forecast.research benchmark --cache .cache/btc.csv --out artifacts/run \
  --source "Yahoo Finance BTC-USD, UTC daily OHLCV" \
  --models persistence moving_average random_forest lstm arima xgboost lightgbm garch chronos \
  --horizons 1 7 --holdout-months 12 --fee-bps 10 --slippage-bps 5
```

Choose the ingestion end date as today's UTC date when repeating in the future.
The latest completed 12 months of **target** dates are untouched by fitting,
complexity selection or probability/interval calibration; all selected models
share exactly those dates, with origins 1 or 7 days earlier. Historical training,
tuning and calibration partitions purge labels that would cross the next
boundary. Models fit once per horizon before the holdout; ARIMA uses a training-only deterministic L-BFGS/Powell optimizer fallback and extends the
fixed-parameter state, GARCH filters known context, Chronos uses fixed pretrained
weights, and reference LSTM trains only on the pre-calibration history. At each
origin, observed holdout bars to that date are available as inputs, but no
future observation or final-holdout model selection is used.

Outputs: `research_benchmark_predictions.csv`, `research_benchmark_metrics.csv`,
`research_benchmark_paper.csv`, `research_benchmark_equity.csv` and
`research_benchmark.json` (SHA-256 of cache, stated provenance, cutoffs,
probability calibration bins, coverage, model runtime and paper metrics).
Visit `/research/benchmark/dashboard` or `/research/benchmark` for read-only
table/JSON. Directional accuracy counts flat predictions as a separate sign;
classifiers separately expose binary Brier, log loss, accuracy and 10-bin ECE.
Chronos coverage is explicitly nominal 80% versus other nominal 90% intervals.
Volatility MAE/RMSE uses realized sum-of-squared log returns; no direction
probability is fabricated for volatility-only, quantile or point-only models.

Paper evaluation uses a fixed forecast sign signal (no holdout threshold
optimization), hypothetical next-day open fills, exit at target close,
non-overlapping 1/7-day positions, no leverage, per-side fees and slippage,
daily mark-to-market, buy-and-hold over exactly the same paper window,
annualized daily Sharpe with zero risk-free rate, and daily max drawdown.
For seven-day positions, trailing incomplete holding windows are omitted.
There is no live trading, and results omit taxes, liquidity and intraday
execution risks. This historical research cannot establish future profitability.
A chosen model failing inference or fit stops the benchmark rather than
silently dropping rows or fabricating results. The original one-day CLI is
unmodified; frozen reference configurations differ from its per-origin retraining.
