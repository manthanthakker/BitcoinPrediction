"""Additive Finthesis component foundation.

The existing btc_forecast application is unchanged. This source package is a
prototype for the component-first architecture, not a second research engine.

From the repository root, import the public contracts via
`PYTHONPATH=src python` (no vendor packages are required). Packaging and CLI
integration arrive later. Each components/<family>/example.py illustrates
its public method signature and declarative manifest, but deliberately raises
NotImplementedError and is not auto-discovered or registered. Real providers,
algorithms and evaluation metrics belong to their own subsequent features.
"""
