"""Long/cash reference strategies. Signals are targets, never orders.

Each strategy instance addresses exactly one configured asset. The context
may contain other assets, which are ignored; an unknown requested asset is
an error. The engine will own portfolio sizing, order/fill timing and costs.
The SMA rule compares the latest close to a same-observation SMA value. It
does not forward-fill a stale indicator or derive its own feature.
"""

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from ...core.contracts import ComponentManifest, DecisionContext, Observation, Signal


@dataclass(frozen=True)
class StrategyMetadata:
    manifest: ComponentManifest
    parameters: tuple[tuple[str, str | int | float], ...]
    input_fields: tuple[str, ...]
    output: str = "Single-asset target weight: 0.0 cash, 1.0 long"


def _manifest(name: str, description: str) -> ComponentManifest:
    return ComponentManifest(
        id=f"reference/{name}", family="strategy", version="0.1.0",
        description=description, license="MIT",
        capabilities=("point-in-time", "single-asset", "long-cash"),
    )


def _validate_asset(asset: str) -> None:
    if not isinstance(asset, str) or not asset.strip():
        raise ValueError("asset must be a non-empty string")


def _asset_rows(asset: str, context: DecisionContext) -> tuple[Observation, ...]:
    rows = tuple(row for row in context.features.rows if row.asset == asset)
    if not rows:
        raise ValueError(f"No observations for configured asset {asset!r}")
    return rows


def _positive_finite(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be finite and positive")
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return float(value)


@dataclass(frozen=True)
class Cash:
    asset: str
    manifest: ClassVar[ComponentManifest] = _manifest("cash", "Always target cash")

    def __post_init__(self) -> None:
        _validate_asset(self.asset)

    @property
    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(self.manifest, (("asset", self.asset),), ())

    def signal(self, context: DecisionContext) -> tuple[Signal, ...]:
        _asset_rows(self.asset, context)
        return (Signal(self.asset, context.decision_at, 0.0),)


@dataclass(frozen=True)
class BuyAndHold:
    asset: str
    manifest: ClassVar[ComponentManifest] = _manifest("buy-and-hold", "Always target a long position")

    def __post_init__(self) -> None:
        _validate_asset(self.asset)

    @property
    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(self.manifest, (("asset", self.asset),), ())

    def signal(self, context: DecisionContext) -> tuple[Signal, ...]:
        _asset_rows(self.asset, context)
        return (Signal(self.asset, context.decision_at, 1.0),)


@dataclass(frozen=True)
class SMALongCash:
    """Target long iff close > SMA * (1 + threshold), otherwise cash.

    Threshold is a fractional premium over the SMA, not percentage points.
    With threshold=0, equality targets cash. During genuine feature warm-up
    (fewer than window distinct close observations and no SMA has been
    supplied), target cash, provided a latest close exists. Once the window
    is full or SMA evidence exists, an absent or unmatched latest value is
    an error. The configured window must match the supplying SMA feature.
    For precomputed SMA supplied with a shorter context, the caller and
    future engine must enforce feature configuration and snapshot provenance.
    """

    asset: str
    threshold: float = 0.0
    window: int = 20
    manifest: ClassVar[ComponentManifest] = _manifest("sma-long-cash", "Close versus trailing SMA")

    def __post_init__(self) -> None:
        _validate_asset(self.asset)
        if type(self.window) is not int or self.window < 1:
            raise ValueError("window must be a positive integer")
        if (isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float))
                or not isfinite(self.threshold) or self.threshold < 0):
            raise ValueError("threshold must be finite and nonnegative")

    @property
    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            self.manifest, (("asset", self.asset), ("threshold", self.threshold),
                            ("window", self.window)),
            ("close", "sma"),
        )

    def signal(self, context: DecisionContext) -> tuple[Signal, ...]:
        rows = _asset_rows(self.asset, context)
        # Different feature plugins can supply fields at the same time.
        # Reject duplicate close/SMA values rather than pick by input order.
        latest = max(row.observed_at for row in rows)
        values: dict[str, float] = {}
        for row in rows:
            if row.observed_at != latest:
                continue
            for field in ("close", "sma"):
                if field not in row.values:
                    continue
                if field in values:
                    raise ValueError(f"Duplicate {field} at latest observation")
                values[field] = _positive_finite(row.values[field], field)
        if "close" not in values:
            raise ValueError("Missing close at latest observation")
        if "sma" not in values:
            close_times = {row.observed_at for row in rows if "close" in row.values}
            if len(close_times) >= self.window or any("sma" in row.values for row in rows):
                raise ValueError("Missing SMA at latest observation")
            weight = 0.0
        else:
            boundary = values["sma"] * (1 + self.threshold)
            if not isfinite(boundary):
                raise ValueError("SMA threshold boundary is non-finite")
            weight = float(values["close"] > boundary)
        return (Signal(self.asset, context.decision_at, weight),)
