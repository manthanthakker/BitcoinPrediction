# Research notebooks (offline)

1. `01_custom_data_model.ipynb`: custom CSV data, feature, model, safe
   checkpoint codec, fit/infer and matched baseline evaluation using SDK.
2. `02_preregister_feature_ablation.ipynb`: freeze the evaluation hypothesis,
   baseline, primary candidate, feature ablation, cutoff, roster and budget;
   run matching evaluations, persist paired evidence and the immutable decision.

The examples intentionally use a synthetic regime change, not market data.
There are no model downloads, keys, agent accounts or real orders.

Launch Jupyter from the checkout with Python paths set to the repository and
its source package; install Jupyter separately if desired:

```sh
export PYTHONPATH="$(pwd)/src:$(pwd)"
jupyter notebook examples/notebooks
```

Each notebook uses a fresh local temporary workspace unless you set
`FINTHESIS_NOTEBOOK_WORKSPACE` to an explicit new directory. Do not reuse the
same directory for a new preregistration after the exact evaluation has
already executed. Evidence JSON/SVG and immutable artifacts remain under the
chosen workspace. Use different workspaces for the two notebooks.

No notebook runtime is required for the default automated checks: the
standard-library contract tests execute every actual code cell in fresh
namespaces/workspaces, preserving cell order, then verify the generated
artifact/report. A kernel UI can render the same notebook without changes.

The examples illustrate extension and evaluation mechanics, not a profitable
financial strategy or independent proof of preregistration time.
