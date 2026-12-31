"""Compatibility launcher for the package-owned offline starter.

From a checkout: PYTHONPATH=src python -m examples.quickstart.run backtest --output-dir /tmp/finthesis-demo
Installed wheel: finthesis-quickstart backtest --output-dir /tmp/finthesis-demo
"""
from finthesis.quickstart import main

if __name__=="__main__":
    main()
