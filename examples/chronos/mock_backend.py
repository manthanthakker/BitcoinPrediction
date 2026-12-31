"""Deterministic test double, NOT Chronos predictions or real fine-tuning."""

import json
from statistics import fmean

from finthesis.components.models.chronos import AdapterWeights


class FixtureMockBackend:
    format = "fixture-mock"

    def __init__(self):
        self.training_histories = None

    def quantiles(self, history, horizon, context_length, adapter=None):
        center = fmean(history)
        if adapter is not None:
            if adapter.format != self.format:
                raise ValueError("Mock backend requires fixture state")
            center = json.loads(adapter.to_bytes())["center"]
        return tuple((center-.01 + step*.001, center+step*.001, center+.01 + step*.001)
                     for step in range(1, horizon+1))

    def fine_tune(self, histories, horizon, config):
        self.training_histories = histories
        center = fmean(value for history in histories for value in history)
        return AdapterWeights.from_bytes(self.format, json.dumps({"center": center}, sort_keys=True).encode())
