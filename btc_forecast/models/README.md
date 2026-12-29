# Forecasting models

Each model family has a single canonical Python module here. Where a model
supports both the original one-day interface and the multi-horizon research
interface, both implementations live in that family file.

| Module | Model |
| --- | --- |
| persistence.py | Persistence baseline |
| moving_average.py | Moving-average baseline |
| random_forest.py | Random Forest |
| lstm.py | LSTM and train-only sequence scaling |
| arima.py | ARIMA and frozen-state continuation |
| xgboost.py | XGBoost return and direction |
| lightgbm.py | LightGBM return, direction and SHAP |
| garch.py | GARCH volatility and intervals |
| chronos.py | Optional local Chronos-Bolt quantile forecasts |
| boosted.py | Shared purged chronological tree training and calibration |
| reference.py | Common frozen reference interface, dispatch and intervals |

The legacy public import paths (for example btc_forecast.lstm,
btc_forecast.xgboost_model, btc_forecast.baselines and
btc_forecast.models.get_models) continue to work. Model versions, formulas,
hyperparameters and CLI/API contracts are unchanged. Heavy optional dependencies
are imported only when the relevant model or explanation is actually run.

For a new model, implement it in its own family module or an explicitly
trusted local plugin and register an adapter as described in
[the experiment guide](../../docs/experiments.md). No dashboard changes are
needed: the experiment runner emits standard artifacts for all adapters.
