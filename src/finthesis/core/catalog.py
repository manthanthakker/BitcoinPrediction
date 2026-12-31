"""Static, reviewed reference catalog. Do not import component implementations.

Entry point strings are opaque discovery metadata. Runtime binding and
configuration conversion are intentionally deferred to the execution layer.
Add a descriptor alongside a reviewed component; catalog entries do not imply
network access, dependency installation, or the right to execute arbitrary code.
"""

from .contracts import ComponentFamily, ComponentManifest
from .registry import ComponentDescriptor, Parameter, Registry, ResourceHints


def _entry(id: str, family: ComponentFamily, description: str, module: str, name: str,
           capabilities: tuple[str, ...], parameters: tuple[Parameter, ...] = (),
           dependencies: tuple[str, ...] = (), optional_dependencies: tuple[str, ...] = (),
           resources: ResourceHints = ResourceHints()) -> ComponentDescriptor:
    manifest = ComponentManifest(id, family, "0.1.0", description, "MIT",
                                 capabilities, dependencies)
    package = "strategies" if family == "strategy" else family + "s"
    return ComponentDescriptor(manifest, f"finthesis.components.{package}.{module}:{name}",
                               parameters, resources=resources,
                               optional_dependencies=optional_dependencies)


def _required(name: str, description: str = "") -> Parameter:
    return Parameter(name, "string", description, required=True)


def _window(default: int, name: str = "window") -> Parameter:
    return Parameter(name, "integer", "Number of observations", default=default, minimum=1)


_FILE_PARAMS = (
    _required("path", "Explicit local input file; no implicit file access"),
    _required("source_revision", "Caller-declared data source revision"),
    _required("license", "Data license, independent of adapter code license"),
    _required("volume_unit"),
    Parameter("delivery_delay", "object", "Optional duration; runtime converts to timedelta"),
)
_ASSET_PARAM = _required("asset", "Single configured asset symbol")
_FEATURE_CAPS = ("point-in-time", "multi-asset")
_STRATEGY_CAPS = ("point-in-time", "single-asset", "long-cash")
_EVAL_CAPS = ("offline", "settled-evidence")
_TRAIN_CAPS = ("point", "probability", "trainable")


BUILTIN_CATALOG: tuple[ComponentDescriptor, ...] = (
    _entry("finthesis/synthetic-bars", "dataset", "Deterministic 85-day synthetic fixture",
           "local", "SyntheticBars", ("snapshot", "ohlcv")),
    _entry("finthesis/local-bars", "dataset",
           "Offline CSV/optional Parquet daily OHLCV; explicit calendar and availability",
           "local", "FileBars", ("snapshot", "ohlcv"),
           (*_FILE_PARAMS, _required("price_unit"),
            Parameter("calendar", "object", "Optional explicit session calendar; runtime converts record")),
           optional_dependencies=("pandas (Parquet)", "pyarrow or fastparquet (Parquet)"),
           resources=ResourceHints(local_files_required=True)),
    _entry("finthesis/legacy-btc-cache", "dataset", "Validate an explicitly supplied local BTC OHLCV cache",
           "legacy_btc", "LegacyBTCBars", ("snapshot", "ohlcv"), _FILE_PARAMS,
           dependencies=("pandas", "numpy"), resources=ResourceHints(local_files_required=True)),
    _entry("technical/lagged-return", "feature", "Lagged simple close return", "technical", "LaggedReturn",
           _FEATURE_CAPS, (_window(1, "lag"),)),
    _entry("technical/sma", "feature", "Simple moving average of close", "technical", "SMA",
           _FEATURE_CAPS, (_window(20),)),
    _entry("technical/ema", "feature", "Exponential moving average of close", "technical", "EMA",
           _FEATURE_CAPS, (_window(20),)),
    _entry("technical/macd", "feature", "Moving average convergence/divergence", "technical", "MACD",
           _FEATURE_CAPS, (_window(12, "fast_window"), _window(26, "slow_window"),
                           _window(9, "signal_window"))),
    _entry("technical/rsi", "feature", "Wilder relative strength index", "technical", "RSI",
           _FEATURE_CAPS, (_window(14),)),
    _entry("technical/volume-sma", "feature", "Rolling mean volume", "technical", "VolumeSMA",
           _FEATURE_CAPS, (_window(20),)),
    _entry("finthesis/log-return", "task", "Close-to-close log-price return", "returns", "LogReturnTask",
           ("point", "utc_day", "session")),
    _entry("finthesis/direction-up", "task", "Probability of a strictly positive close-to-close price return",
           "direction", "DirectionUpTask", ("probability", "utc_day", "session")),
    _entry("finthesis/persistence", "model", "Zero log-return or neutral direction baseline",
           "baselines", "Persistence", ("point", "probability", "inference-only")),
    _entry("finthesis/historical-mean", "model", "Per-asset mean settled target",
           "baselines", "HistoricalMean", _TRAIN_CAPS),
    _entry("finthesis/random-forest", "model", "Fixed seeded sklearn forest on explicit feature vectors",
           "random_forest", "RandomForest", _TRAIN_CAPS,
           (Parameter("feature_fields", "array", required=True, item_type="string"),
            Parameter("seed", "integer", default=42, minimum=0, maximum=2**32-1)),
           dependencies=("scikit-learn==1.6.1",)),
    _entry("reference/cash", "strategy", "Always target cash", "reference", "Cash",
           _STRATEGY_CAPS, (_ASSET_PARAM,)),
    _entry("reference/buy-and-hold", "strategy", "Always target a long position", "reference", "BuyAndHold",
           _STRATEGY_CAPS, (_ASSET_PARAM,)),
    _entry("reference/sma-long-cash", "strategy", "Close versus trailing SMA", "reference", "SMALongCash",
           _STRATEGY_CAPS, (_ASSET_PARAM, _window(20),
                            Parameter("threshold", "number", default=0.0, minimum=0))),
    _entry("reference/return-errors", "evaluator", "Log-return forecast MAE and RMSE",
           "reference", "ReturnErrors", _EVAL_CAPS),
    _entry("reference/direction-scores", "evaluator", "Binary up-direction metrics",
           "reference", "DirectionScores", _EVAL_CAPS,
           (Parameter("threshold", "number", default=0.5, exclusive_minimum=0, exclusive_maximum=1),
            Parameter("epsilon", "number", default=1e-15, exclusive_minimum=0, exclusive_maximum=0.5))),
    _entry("reference/portfolio-scores", "evaluator", "Simulated net-equity metrics",
           "reference", "PortfolioScores", _EVAL_CAPS, (_required("period"), _required("currency"))),
)


def builtin_registry() -> Registry:
    """Create an independent registry of reviewed, static reference entries."""
    return Registry(BUILTIN_CATALOG)
