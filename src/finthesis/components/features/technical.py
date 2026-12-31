"""Dependency-free reference indicators with explicit point-in-time semantics.

Windows count observations, not calendar days. Each asset has independent
state. Inputs are sorted by observation timestamp; duplicate asset/timestamp
pairs (including revisions) must be resolved by the dataset provider. Missing
fields, non-finite values, nonpositive prices, and negative volumes are errors,
not silently imputed. Warm-up rows are omitted. Outputs carry the latest
availability timestamp of their inputs, so delayed observations cannot become
visible to decisions before they were actually available.

EMA is seeded with the arithmetic mean of the first full window. MACD uses
the same EMA convention; RSI uses Wilder smoothing. There is no implicit
resampling, rounding, adjustment, or look-ahead.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite
from typing import ClassVar, Iterator

from ...core.contracts import ComponentManifest, FeatureBatch, Observation, ObservationContext


@dataclass(frozen=True)
class FeatureMetadata:
    """Concrete configuration and schema for a reference feature instance."""

    manifest: ComponentManifest
    parameters: tuple[tuple[str, int], ...]
    input_field: str
    output_fields: tuple[str, ...]
    availability: str = "Maximum available_at of all contributing observations"


def _manifest(name: str, description: str) -> ComponentManifest:
    return ComponentManifest(
        id=f"technical/{name}", family="feature", version="0.1.0",
        description=description, license="MIT",
        capabilities=("point-in-time", "multi-asset"),
    )


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _series(
    context: ObservationContext, field: str,
) -> Iterator[list[tuple[Observation, float]]]:
    grouped: dict[str, list[tuple[Observation, float]]] = {}
    seen: set[tuple[str, datetime]] = set()
    for row in context.observations:
        key = (row.asset, row.observed_at)
        if key in seen:
            raise ValueError(f"Duplicate observation: {key}")
        seen.add(key)
        if field not in row.values:
            raise ValueError(f"Missing {field!r} for {key}")
        value = row.values[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"Non-finite or invalid {field!r} for {key}")
        if (field == "close" and value <= 0) or (field == "volume" and value < 0):
            raise ValueError(f"Invalid {field!r} for {key}")
        grouped.setdefault(row.asset, []).append((row, float(value)))
    for asset in sorted(grouped):
        yield sorted(grouped[asset], key=lambda pair: pair[0].observed_at)


def _row(source: Observation, available_at: datetime, **values: float) -> Observation:
    if not all(isfinite(value) for value in values.values()):
        raise ValueError("Feature calculation produced a non-finite value")
    return Observation(source.asset, source.observed_at, available_at, values)


class _EMAState:
    def __init__(self, window: int) -> None:
        self.window = window
        self.alpha = 2.0 / (window + 1)
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.window:
                self.value = fsum(v / self.window for v in self.seed)
                self.seed.clear()
        else:
            self.value = self.alpha * value + (1 - self.alpha) * self.value
        return self.value


@dataclass(frozen=True)
class LaggedReturn:
    """Simple return close[t] / close[t-lag] - 1."""

    lag: int = 1
    manifest: ClassVar[ComponentManifest] = _manifest("lagged-return", "Lagged simple close return")

    def __post_init__(self) -> None:
        _positive_integer(self.lag, "lag")

    @property
    def metadata(self) -> FeatureMetadata:
        return FeatureMetadata(self.manifest, (("lag", self.lag),), "close", ("lagged_return",))

    def transform(self, context: ObservationContext) -> FeatureBatch:
        output = []
        for series in _series(context, "close"):
            for i in range(self.lag, len(series)):
                row, value = series[i]
                _, past_value = series[i - self.lag]
                # Intermediate observations determine which row is lagged.
                available = max(item.available_at for item, _ in series[i-self.lag:i+1])
                output.append(_row(row, available,
                                   lagged_return=value / past_value - 1))
        return FeatureBatch(tuple(output))


@dataclass(frozen=True)
class SMA:
    window: int = 20
    manifest: ClassVar[ComponentManifest] = _manifest("sma", "Simple moving average of close")

    def __post_init__(self) -> None:
        _positive_integer(self.window, "window")

    @property
    def metadata(self) -> FeatureMetadata:
        return FeatureMetadata(self.manifest, (("window", self.window),), "close", ("sma",))

    def transform(self, context: ObservationContext) -> FeatureBatch:
        output = []
        for series in _series(context, "close"):
            window: deque[tuple[Observation, float]] = deque(maxlen=self.window)
            for row, value in series:
                window.append((row, value))
                if len(window) == self.window:
                    output.append(_row(row, max(item.available_at for item, _ in window),
                                       sma=fsum(v / self.window for _, v in window)))
        return FeatureBatch(tuple(output))


@dataclass(frozen=True)
class EMA:
    window: int = 20
    manifest: ClassVar[ComponentManifest] = _manifest("ema", "Exponential moving average of close")

    def __post_init__(self) -> None:
        _positive_integer(self.window, "window")

    @property
    def metadata(self) -> FeatureMetadata:
        return FeatureMetadata(self.manifest, (("window", self.window),), "close", ("ema",))

    def transform(self, context: ObservationContext) -> FeatureBatch:
        output = []
        for series in _series(context, "close"):
            state = _EMAState(self.window)
            available = series[0][0].available_at
            for row, value in series:
                available = max(available, row.available_at)
                ema = state.update(value)
                if ema is not None:
                    output.append(_row(row, available, ema=ema))
        return FeatureBatch(tuple(output))


@dataclass(frozen=True)
class MACD:
    fast_window: int = 12
    slow_window: int = 26
    signal_window: int = 9
    manifest: ClassVar[ComponentManifest] = _manifest("macd", "Moving average convergence/divergence")

    def __post_init__(self) -> None:
        for name in ("fast_window", "slow_window", "signal_window"):
            _positive_integer(getattr(self, name), name)
        if self.fast_window >= self.slow_window:
            raise ValueError("fast_window must be smaller than slow_window")

    @property
    def metadata(self) -> FeatureMetadata:
        return FeatureMetadata(
            self.manifest,
            (("fast_window", self.fast_window), ("slow_window", self.slow_window),
             ("signal_window", self.signal_window)),
            "close", ("macd", "macd_signal", "macd_histogram"),
        )

    def transform(self, context: ObservationContext) -> FeatureBatch:
        output = []
        for series in _series(context, "close"):
            fast, slow, signal = map(_EMAState, (self.fast_window, self.slow_window, self.signal_window))
            available = series[0][0].available_at
            for row, value in series:
                available = max(available, row.available_at)
                a, b = fast.update(value), slow.update(value)
                if a is None or b is None:
                    continue
                macd = a - b
                sig = signal.update(macd)
                if sig is not None:
                    output.append(_row(row, available, macd=macd,
                                       macd_signal=sig, macd_histogram=macd - sig))
        return FeatureBatch(tuple(output))


@dataclass(frozen=True)
class RSI:
    window: int = 14
    manifest: ClassVar[ComponentManifest] = _manifest("rsi", "Wilder relative strength index")

    def __post_init__(self) -> None:
        _positive_integer(self.window, "window")

    @property
    def metadata(self) -> FeatureMetadata:
        return FeatureMetadata(self.manifest, (("window", self.window),), "close", ("rsi",))

    def transform(self, context: ObservationContext) -> FeatureBatch:
        output = []
        for series in _series(context, "close"):
            previous, prev_value = series[0]
            available = previous.available_at
            gains, losses = [], []
            avg_gain = avg_loss = 0.0
            for i, (row, value) in enumerate(series[1:], 1):
                available = max(available, row.available_at)
                change = value - prev_value
                gain, loss = max(change, 0.0), max(-change, 0.0)
                prev_value = value
                if i <= self.window:
                    gains.append(gain)
                    losses.append(loss)
                    if i < self.window:
                        continue
                    avg_gain, avg_loss = fsum(v / self.window for v in gains), fsum(v / self.window for v in losses)
                else:
                    avg_gain += (gain - avg_gain) / self.window
                    avg_loss += (loss - avg_loss) / self.window
                if avg_gain == 0 and avg_loss == 0:
                    rsi = 50.0
                elif avg_loss == 0:
                    rsi = 100.0
                else:
                    # Scaling first avoids more extreme intermediate ratios.
                    scale = max(avg_gain, avg_loss)
                    rsi = 100 * (avg_gain / scale) / (avg_gain / scale + avg_loss / scale)
                output.append(_row(row, available, rsi=rsi))
        return FeatureBatch(tuple(output))


@dataclass(frozen=True)
class VolumeSMA:
    """Raw volume and mean volume over a full trailing observation window."""

    window: int = 20
    manifest: ClassVar[ComponentManifest] = _manifest("volume-sma", "Rolling mean volume")

    def __post_init__(self) -> None:
        _positive_integer(self.window, "window")

    @property
    def metadata(self) -> FeatureMetadata:
        return FeatureMetadata(self.manifest, (("window", self.window),), "volume", ("volume", "volume_sma"))

    def transform(self, context: ObservationContext) -> FeatureBatch:
        output = []
        for series in _series(context, "volume"):
            window: deque[tuple[Observation, float]] = deque(maxlen=self.window)
            for row, value in series:
                window.append((row, value))
                if len(window) == self.window:
                    output.append(_row(row, max(item.available_at for item, _ in window),
                                       volume=value, volume_sma=fsum(v / self.window for _, v in window)))
        return FeatureBatch(tuple(output))
