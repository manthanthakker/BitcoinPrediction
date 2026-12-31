# Optional Chronos-Bolt Tiny

Finthesis includes a zero-shot adapter for the **Amazon Chronos-Bolt Tiny**
patch-based encoder/decoder forecaster. It is a distinct model architecture
from Chronos-2, but uses the same reviewed optional Chronos runtime. It
predicts median future close levels and converts only the terminal median
to the declared close-to-close log-return. It is not a trading strategy.

## Provenance and limits

- Model: [amazon/chronos-bolt-tiny](https://huggingface.co/amazon/chronos-bolt-tiny);
  Apache-2.0 model license. Adapter code is MIT. No upstream weights or data
  are redistributed here.
- Fixed revision: [6904c2c38d12fb281d38cbf589c9171bfc050066](https://huggingface.co/amazon/chronos-bolt-tiny/commit/6904c2c38d12fb281d38cbf589c9171bfc050066)
  (published November 13, 2024). The adapter conservatively rejects origins
  before November 14 UTC. The publisher has not certified an exact pretraining
  data cutoff or absence of financial-series overlap; a publication gate is
  **not** proof of an unseen holdout.
- Files: config.json (canonical JSON SHA-256
  `3cfe95c0fdf64f859f1f033e48d3f3b02d39660c49ab1fe5be392e20897e93ef`);
  model.safetensors (34.6 MB; [publisher's SHA-256](https://huggingface.co/amazon/chronos-bolt-tiny/blob/main/model.safetensors)
  `75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32`).
  Only exact verified bytes are copied to an isolated local temporary directory;
  no pickle, remote custom code, fallback model, or implicit download.
- Reviewed runtime: [Chronos v2.3.2 API](https://github.com/amazon-science/chronos-forecasting/blob/v2.3.2/src/chronos/chronos_bolt.py).
  Install the separate existing `requirements-chronos2.txt` environment only
  if needed. CPU float32; 9M parameter weights; per-asset sequential inference,
  16–2048 daily closes, native 1–64 day horizon only. Estimated resource hint
  2 GiB memory / one CPU core, not a measured guarantee. Constrain process
  threads and run budget in your host; the runtime executor checks cooperatively.
- UTC-daily positive contiguous closes only; exact target calendar, no padding
  of missing observations, no rolling forecasts longer than 64, no fitting,
  no adaptation, no prediction of open prices or equity session calendars.

## Execution

The catalog entry is `finthesis/chronos-bolt-tiny@0.1.0`. Pass the existing
local pinned checkpoint directory as `checkpoint_path` and choose
`context_length` (default 64). Use the usual point log-return task, UTC-day
horizon and point-in-time sequence inference through the trusted runtime.
Provision the two files yourself from the exact revision outside any research
run. No credentials or hosted model API are necessary.

Default contract checks use an intentionally simple **mock backend**, not
actual model results:

    PYTHONPATH=src python -S -m unittest -v tests.contracts.bolt_adapter_cases

The matched synthetic fixture uses six identical origin/target keys, a
zero-return Persistence baseline, deterministic rising close prices and
a fixture-only arithmetic prediction of the known increment. The mock's
MAE is zero by construction. This tests wiring, not model quality.

Actual checkpoint execution is separately and explicitly opt-in:

    FINTHESIS_BOLT_CHECKPOINT=/path/to/verified/model PYTHONPATH=src \
      python -m unittest -v tests.contracts.bolt_adapter_cases

The real smoke prints matched synthetic MAE/RMSE and other independent
metrics, with the same fixture and baseline. It makes no superiority
assertion. In the development environment neither the optional runtime nor
the pinned files were present, so the real test was **not run**. Do not
present mocked scores as measured foundation-model accuracy.

Additional optional families (e.g., IBM TinyTimeMixer or a diffusion
forecaster) should be reviewed separately with pinned rights, cutoffs/overlap
limitations, actual backend tests, and a matched preregistered baseline.
