"""Finthesis, a local agent-native financial research framework.

The additive source package does not change the legacy btc_forecast API.
Use finthesis.sdk for executable local research; components implement public
contracts in finthesis.core.contracts. Catalog discovery is metadata-only;
optional dependencies are imported only by explicit reviewed adapters.

Install locally with pip install . (no base runtime dependencies). Run
finthesis-quickstart --help for synthetic, reproducible offline examples.
Optional CPU-model dependencies require a separate environment and explicitly
installed CPU PyTorch wheels. No LLM, network service, or paid API is required.
"""
__version__ = "0.1.0"
