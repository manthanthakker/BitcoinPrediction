# Point-in-time feature store

Technical indicators remain the default. An optional private feature block adds a
namespace of numerical columns to the model input; labels stay separate.
XGBoost, LightGBM and Random Forest use the ordered schema fitted at training
time. Reference price-only and volatility models do not consume these columns.
LightGBM gain and TreeSHAP labels follow its fitted schema.

Use `csv_feature_block` for private locally cached daily scores (for example
FinBERT, Qwen, analyst/scorer output), or `external_feature_block` to load a
checksum-verified provider snapshot (for example Coin Metrics on-chain metrics).
A CSV must have `observed_at`, the named numerical fields, and preferably
`available_at` for actual release time. If publication timestamps are missing,
an explicit conservative `lag_days>=1` is required. That is an assumption,
**not proof of historical availability or vintage correctness**.

    from btc_forecast.data import read_cache
    from btc_forecast.technical import make_research_dataset
    from btc_forecast.features import csv_feature_block, augment_dataset
    from btc_forecast.xgboost_model import fit_xgboost

    bars = read_cache(".cache/btc.csv")
    ds = make_research_dataset(bars, 7)
    news = csv_feature_block("news", ".cache/news_scores.csv", ("score",),
                             lag_days=2, max_age_days=3, missing="zero")
    ds = augment_dataset(ds, [news])
    fitted = fit_xgboost(ds, ds.features.index[-1], 7)
    print(fitted.feature_names)

Availability is evaluated against the completed UTC daily bar close
(origin label plus one day); it must not precede observation. A revision is only
visible after its recorded publication; late older revisions cannot displace
newer observations. Age is measured from observation time, not fetch time.
By default missing/stale features raise. Explicit `missing="zero"` is appropriate
for an encoding such as absent news (with a separate has_observation indicator);
`missing="drop"` permits incomplete feature warmup but aligned benchmarks must
reject missing holdout dates. Never silently fill missing market data with zero.
Do not use retrospective votes, labels derived from future prices, or unverified
archive publication timestamps as causal features. Keep source files and all
derived data in a private ignored cache; respect upstream rights and terms.
