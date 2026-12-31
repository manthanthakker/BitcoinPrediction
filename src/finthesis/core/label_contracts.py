"""Optional label-building contract for supervised research tasks."""

from datetime import datetime
from typing import Iterable, Protocol, runtime_checkable

from .contracts import Observation, SettledLabel, Task, TaskRequest


@runtime_checkable
class SessionSchedule(Protocol):
    """Explicit session close sequence, independent of observed market bars."""

    @property
    def id(self) -> str: ...

    @property
    def closes(self) -> tuple[datetime, ...]: ...


@runtime_checkable
class LabelTask(Task, Protocol):
    """An optional Task that constructs independently settled labels."""

    @property
    def METRICS(self) -> tuple[str, ...]: ...

    def labels(
        self,
        request: TaskRequest,
        observations: Iterable[Observation],
        cutoff: datetime,
        *,
        calendar: SessionSchedule | None = None,
        price_field: str = "close",
    ) -> tuple[SettledLabel, ...]: ...
