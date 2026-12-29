# Modular research experiments

The previous CLI, API and nine reference models remain available. Each model
family now has its own canonical module in [btc_forecast/models](../btc_forecast/models/README.md);
shared training and reference calibration helpers live alongside them. Legacy
imports remain compatibility shims. This
separate config-driven path is offline-first and can run variants of the same
adapter (for example price-only and price+news XGBoost) on **identical target
dates**, with explicit feature and scorer selection.

    python -m btc_forecast.experiment list-plugins
    python -m btc_forecast.experiment run --config examples/experiment.json
    python -m btc_forecast.experiment list-runs

Supply an existing validated private BTC daily cache; this command never
downloads data. Default output is ignored artifacts/experiments. The JSON
example selects three built-ins. You may select any of the nine baseline/tree/
LSTM/ARIMA/GARCH/Chronos adapters; Chronos still requires the explicitly cached
optional pinned CPU checkpoint. Only boosted tree and RF adapters accept
external features; the runner rejects pretending that a price-only model uses
external data. Fixed default hyperparameters keep benchmarks comparable. To
use different parameters, register another adapter.

## Config and causal evaluation

- data: provider + options + display name. Built-in csv accepts a cache path and
  source description; external-cache accepts a key and root from the private
  external-data cache.
- feature_sets: named lists of registered feature provider and options (price
  is an empty list by default). See feature-store.md.
- models: unique variant id, registered adapter, feature-set name, optional
  options (custom adapters). Example examples/experiment_news_onchain.json
  consumes a private numeric score CSV and a private on-chain cache; do not
  commit or share them. FinBERT/Qwen daily scores can be ingested as a numerical
  block after assigning auditable observed_at/available_at. For already
  as-of-aligned scores, use the original decision timestamp as available_at;
  do not introduce future-derived sentiment or assume a later-curated archive
  was available then. Use explicit neutral/no-news encoding only when justified.
  The example on-chain 3-day lag is an exploratory assumption, not proof of
  historical vintage or actual release time. No new real benchmark is claimed.
- horizons: 1 or 7 days. holdout_months selects a common final window.
  refit_every_days null freezes models at the first historical origin;
  a positive integer refits walk-forward at that interval. All retained
  training labels must be settled at each cutoff; partial holdout dates fail.
- scorers: forecast and/or paper; paper uses hypothetical nonoverlapping
  cash/long at next open, configured fees and slippage. Custom scores may
  appear alongside the default metrics.
- prospective true makes a separate estimate from the latest completed bar;
  no target actual is fabricated. Check generated_at and target_status: using
  an old cache creates a historical-origin estimate, not a current forecast.

Run artifacts: config.json, manifest.json (schema version, exact source/config/
code hashes, package versions, feature provenance and cutoffs),
predictions.csv, metrics.json, paper.json, equity.csv, prospective.csv and
training.json. Each file hash and row count is validated. New runs use unique
directories and an atomic publish; previous results are not overwritten.
Private configs, datasets and outputs should remain on disk, not in GitHub.

## Plug in trusted Python code

The registry has four independent namespaces; register explicit adapters in
a local module. Importing Python executes code, so only use your trusted local
modules, explicitly with the CLI option before the subcommand:

    python -m btc_forecast.experiment --plugin examples.research_plugin list-plugins

The runnable examples/research_plugin.py implements a custom mean-return model
and bias scorer. Add an entry {"id":"mean","adapter":"example-mean",
"features":"price","options":{"lookback":30}} to a local config and add
"mean-bias" to scorers. No global model list edits are required.

- data.add(name, function): function(options) returns DataSnapshot(bars,
  provenance). Bars must pass the existing UTC OHLCV validator.
- features.add(name, function): function(options) returns FeatureBlock, with
  validated field schema, observation/publication timestamps and provenance.
- models.add(name, ModelAdapter(fit,predict,accepts_external=False)): fit gets
  FitContext containing only bars and feature rows available at cutoff and
  labels settled by cutoff. Predict gets one cutoff/origin context, no target
  labels, historical bars/feature rows, and returns a single forecast price
  and model_version, optionally probability_up and complete lower/upper/
  interval_level. The runner validates and derives canonical timestamps/log
  returns. Explicitly declare accepts_external=True if using added features.
  Fitted object may expose JSON-serializable metadata. Built-ins use their
  existing audited batch prediction logic and internal causal slicing.
- scorers.add(name, function): function(rows,bars,context) consumes actuals only
  after predictions and returns a dict with optional metrics, paper and equity.
  Numerical scores are JSON-serializable; do not mutate or tune models on
  holdout results. Keep callbacks pure and local. Do not execute network,
  payment, trade or credential operations.

Unknown names, duplicated IDs, stale/missing holdout feature data, unsupported
input capabilities, incorrect horizons, crossed intervals and tampered files
fail rather than generating plausible but invalid scores.
