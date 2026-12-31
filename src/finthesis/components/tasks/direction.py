"""Binary close-to-close up direction; ties are not up."""

from datetime import datetime
from typing import Iterable

from ...core.contracts import (
    ComponentManifest, Observation, SettledLabel, TaskDefinition, TaskRequest,
)
from ...core.label_contracts import SessionSchedule
from .targets import build_labels, validate_request

MANIFEST = ComponentManifest(
    id="finthesis/direction-up", family="task", version="0.1.0",
    description="Probability of a strictly positive close-to-close price return",
    license="MIT", capabilities=("probability", "utc_day", "session"),
)


class DirectionUpTask:
    """Predict P(future price > origin price), with labels 0 or 1."""

    METRICS = ("brier", "log_loss")

    def define(self, request: TaskRequest) -> TaskDefinition:
        validate_request(request, MANIFEST.id)
        return TaskDefinition(request, "probability")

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
            request, observations, cutoff, lambda origin, future: float(future > origin),
            calendar=calendar, price_field=price_field,
        )
