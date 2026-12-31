"""MIT-licensed synthetic contributor example; no actual external authorship."""
from dataclasses import dataclass
from math import fsum, isfinite
from typing import ClassVar

from finthesis.core.contracts import ComponentManifest, FeatureBatch, Observation
from finthesis.core.registry import Compatibility, ComponentDescriptor, Parameter


@dataclass(frozen=True)
class WindowMean:
    window: int = 3
    manifest: ClassVar = ComponentManifest(
        "pilot/window-mean", "feature", "0.1.0", "Trailing observation mean",
        "MIT", ("point-in-time", "multi-asset"))

    def __post_init__(self):
        if type(self.window) is not int or self.window < 1:
            raise ValueError("Positive integer window required")

    def transform(self, context):
        groups = {}
        for row in context.observations:
            value = row.values.get("close")
            if (type(value) not in (int, float) or not isfinite(value)
                    or value <= 0):
                raise ValueError("Finite positive close required")
            groups.setdefault(row.asset, []).append(row)
        output = []
        for asset, rows in sorted(groups.items()):
            rows.sort(key=lambda row: row.observed_at)
            if len({row.observed_at for row in rows}) != len(rows):
                raise ValueError("Duplicate observation")
            for index in range(self.window, len(rows) + 1):
                batch = rows[index-self.window:index]
                output.append(Observation(asset, batch[-1].observed_at,
                    max(row.available_at for row in batch),
                    {"sma": fsum(row.values["close"] / self.window for row in batch)}))
        return FeatureBatch(tuple(output))


DESCRIPTOR = ComponentDescriptor(
    WindowMean.manifest, "window_mean:WindowMean",
    (Parameter("window", "integer", default=3, minimum=1),),
    compatibility=Compatibility(required_fields=("close",), provided_fields=("sma",)))
