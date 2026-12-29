# Optional Chronos-2 research

The new `chronos2` experiment adapter uses [autogluon/chronos-2-synth](https://huggingface.co/autogluon/chronos-2-synth/tree/3607918a9fd027d5c465d8213e46b98e2c041cea),
an Apache-2.0 synthetic-only pretrained 120M model (publisher's training-data
description). It does not replace the original Chronos-Bolt adapter. Pinned
revision 3607918a9fd027d5c465d8213e46b98e2c041cea; downloaded weight SHA-256
920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e.

Install in a separate CPU environment: first CPU torch 2.6.0 from the official
CPU index, then `pip install -r requirements-chronos2.txt` plus required core
packages. Do not combine incompatible optional Chronos dependency locks.
Explicitly cache the checkpoint using `python -m btc_forecast.research prepare-chronos2`.
Inference defaults to offline weights; no Bedrock, hosted inference or credentials.
The adapter may be chosen by name in the experiment CLI or research forecast CLI.
Quantile predictions independently use only completed history, cross-learning
disabled. The input is the rolling h-day log-return series; its predicted value
at terminal horizon h is log(close[t+h]/close[t]), so exponentiating the
individual terminal quantiles is coherent, unlike summing marginal quantiles.
The 10/50/90 quantiles are nominal 80% intervals, not calibrated direction
probabilities. No model accuracy or trading profit guarantee.

## Chronological rolling windows

    python -m btc_forecast.chronos_windows --cache .cache/btc.csv --holdout-months 12 --horizons 1 7

The command prints metadata only (no source rows). Train windows are fixed
128-observation histories plus h target steps, stride h, followed by a
separate 180-day validation section. Every target step lies within its split;
the 7-day series additionally purges the constituent daily-return overlap
at the boundary. Validation context may include prior observations, not future
values. Model-selection labels end at or before the first test origin.
The 365 final target dates (on the verified 2025-12-29–2026-12-28 cohort)
are identical across models/horizons; the rolling daily 7-day test predictions
overlap and uncertainty estimates must account for that dependence.

## Private LoRA fine-tuning

Use the config-driven registry adapter `chronos2_lora` with options
`{"output_root":".cache/chronos2","steps":64,"batch_size":4,
"learning_rate":0.00001,"validation_days":180}`. Optionally pass
`checkpoint` as the directory of exact pinned, checksum-verified source
weights; both base and LoRA adapters accept that local path.

The official Chronos2Pipeline.fit API uses PEFT LoRA rank 4, alpha 8, q/v
attention projections, zero dropout, seed 42, CPU AdamW, deterministic mode,
and separate chronological validation. A trainer callback verifies that
trainable parameters are strictly fewer than total (refuses full-training
fallback), captures actual counts, and writes per-step loss and validation
logs incrementally in the private ignored directory. Best model selection
uses validation loss only; no final holdout targets are passed to training.
A two-step real BTC CPU smoke verified 294,912 trainable / 119,280,800 total
parameters (0.2472%). This establishes functionality, not forecast quality.

## Matched evaluation

    python -m btc_forecast.chronos_evaluation --run <private-run-dir> --cache .cache/btc.csv --out artifacts/experiments

Optional `--prior` accepts a previously produced forecast-only CSV;
`--prior-sha256` is required and `--prior-models chronos` selects prior
Chronos-Bolt forecasts. Source price cache hash, every model's target dates,
origin-to-target horizon, and actual close prices are verified. New
comparison artifacts are immutable and use the same standard dashboard format.
Point MAE/RMSE/direction and nominal interval coverage are reported; explicit
Chronos q10/q50/q90 forecasts additionally report their mean USD pinball loss.
The 14-day circular paired block bootstrap accommodates correlated overlapping
weekly outcomes (2,000 resamples, deterministic seed); intervals are descriptive
and not multiple-comparison adjusted. The paper-only cost simulation remains
hypothetical and does not place trades or guarantee returns.

The validated private historical experiment uses the same source cache and
target dates as the earlier baseline. Metrics, forecasts, training logs and
weights are private artifacts rather than Git files; interpret small changes
relative to strong price-only baselines and paired uncertainty.

## Dashboard

Open the existing experiment dashboard at `/experiments` and select a matched
comparison. Training and validation loss are shown per horizon alongside
actual/predicted prices, uncertainty bands, paired MAE intervals and provenance.
Training artifacts are read-only and never retrieved from an external service.

## Multivariate LoRA

The `chronos2_lora_multivariate` registry adapter accepts explicitly named
point-in-time feature-store columns via `covariate_columns` (e.g.
`chain__active_change`, `chain__tx_change`, `market__spy_return`). Set publication
lags and maximum ages in the feature provider configuration, use only private
legally available caches, and match univariate and multivariate target dates.
Training and validation windows redact all covariate values after their origin;
forecast contexts use only past covariates and never supply future covariates.
A multivariate input expands the number of variates per sample; use a batch
size proportional to those variates to approximately match the number of
training windows per update. Source publication/vintage assumptions must be
disclosed. Compare only dates with complete source coverage; lag assumptions
do not prove historical availability.

## Chronos-3 Mini

Use a separate environment (`requirements-chronos3.txt`) and prepare the pinned
checkpoint with `python -m btc_forecast.research prepare-chronos3`. Set the
experiment registry adapter to `chronos3`, with an optional verified local
`checkpoint` directory. This uses CPU only, no text or paid inference, and
independent univariate contexts (`cross_learning=False`). The official
[training data card](https://huggingface.co/amazon/chronos-3-mini/blob/main/TRAINING_DATA.md)
discloses January 15, 2025 as its pretraining cutoff; no synthetic-only Mini
checkpoint is established. Historical source overlap before the cutoff is not
excluded. Evaluation before the published cutoff is rejected. Do not mix
Chronos-2 and Chronos-3 dependency locks in one environment.

## Matched technical ablation

Adapter `chronos2_ablation` accepts group A (returns only), B (volume change,
historical volatility and normalized ATR), C (B plus RSI, normalized MACD
and moving-average ratios), and D (C plus explicit namespaced lagged external
columns). All groups use the same feature-set start and complete holdout dates;
even A clips its training start to the matched cohort. `mode` is `zero-shot`
or `lora`; LoRA uses four windows per update (batch size scaled to number of
variates), identical seed, validation and steps. No future covariates are
supplied. Compare A/B/C on full price coverage, then A/B/C/D on the same
alternate cohort if external data ends earlier. Repeated use of historical
test dates is exploratory, not a new independent holdout. Use prospective
unseen evaluation before drawing operational conclusions.

Run the example with `python -m btc_forecast.experiment run --config examples/chronos2_technical_ablation.json --out artifacts/experiments`. The 16-step schedule is a bounded exploratory pilot, not comparable to 64-step runs.
