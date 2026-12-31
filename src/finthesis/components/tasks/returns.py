"""Close-to-close log-price return, not total return.

Pass an explicitly adjusted price field if corporate-action-normalized
returns are required. This task does not adjust prices or model dividends.
"""

from datetime import datetime
from math import log
from typing import Iterable

from ...core.contracts import (
    ComponentManifest, Observation, SettledLabel, TaskDefinition, TaskRequest,
)
from ...core.label_contracts import SessionSchedule
from .targets import build_labels, validate_request

MANIFEST = ComponentManifest(
    id="finthesis/log-return", family="task", version="0.1.0",
    description="Close-to-close log-price return", license="MIT",
    capabilities=("point", "utc_day", "session"),
)


class LogReturnTask:
    """Predict the continuous log return; metrics operate on return units."""

    METRICS = ("mae", "rmse")

    def define(self, request: TaskRequest) -> TaskDefinition:
        validate_request(request, MANIFEST.id)
        return TaskDefinition(request, "point")

    def labels(
        self,
        request: TaskRequest,
        observations: Iterable[Observation],
        cutoff: datetime,
        *,
        calendar: SessionSchedule | None = None,
        price_field: str = "close",
    ) -> tuple[SettledLabel, ...]:
        self.define(request)
        return build_labels(
            request, observations, cutoff, lambda origin, future: log(future) - log(origin),
            calendar=calendar, price_field=price_field,
        )


QUANTILE_MANIFEST = ComponentManifest(
    id="finthesis/log-return-quantiles", family="task", version="0.1.0",
    description="Quantiles of close-to-close log-price return", license="MIT",
    capabilities=("quantile", "utc_day", "session"),
)


class QuantileLogReturnTask(LogReturnTask):
    """Same realized log-return labels, but forecasts are quantile distributions."""
    manifest = QUANTILE_MANIFEST

    METRICS = ("pinball", "coverage")

    def define(self, request: TaskRequest) -> TaskDefinition:
        validate_request(request, QUANTILE_MANIFEST.id)
        return TaskDefinition(request, "quantile")
