"""Static, reviewed reference catalog. Do not import component implementations.

Entry point strings are opaque discovery metadata. Runtime binding and
configuration conversion are intentionally deferred to the execution layer.
Add a descriptor alongside a reviewed component; catalog entries do not imply
network access, dependency installation, or the right to execute arbitrary code.
"""

from dataclasses import dataclass
from typing import Iterable, Literal

from .contracts import ComponentFamily, ComponentManifest
from .registry import Compatibility, ComponentDescriptor, Parameter, Registry, ResourceHints


def _entry(id: str, family: ComponentFamily, description: str, module: str, name: str,
           capabilities: tuple[str, ...], parameters: tuple[Parameter, ...] = (),
           dependencies: tuple[str, ...] = (), optional_dependencies: tuple[str, ...] = (),
           resources: ResourceHints = ResourceHints(),
           compatibility: Compatibility = Compatibility()) -> ComponentDescriptor:
    manifest = ComponentManifest(id, family, "0.1.0", description, "MIT",
                                 capabilities, dependencies)
    package = "strategies" if family == "strategy" else family + "s"
    return ComponentDescriptor(manifest, f"finthesis.components.{package}.{module}:{name}",
                               parameters, resources=resources,
                               optional_dependencies=optional_dependencies, compatibility=compatibility)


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
_OHLCV = ("open", "high", "low", "close", "volume")
_MODEL_TASKS = ("finthesis/log-return", "finthesis/direction-up")
_MODEL_COMPAT = Compatibility(task_outputs=("point", "probability"), supported_tasks=_MODEL_TASKS,
                              checkpoint="required")
_LOG_RETURN = Compatibility(task_outputs=("point",),
                            horizon_units=("utc_day", "session"))
_DIRECTION = Compatibility(task_outputs=("probability",),
                           horizon_units=("utc_day", "session"))
_CHRONOS_TASKS = ("finthesis/log-return", "finthesis/log-return-quantiles")
_CHRONOS_DEPS = ("chronos-forecasting==2.3.2", "torch==2.6.0", "transformers==4.57.6",
                 "safetensors==0.6.2", "peft==0.18.1")
_CHRONOS_PARAMS = (
    _required("checkpoint_path", "Explicit local pinned checkpoint directory; no auto-download"),
    Parameter("context_length", "integer", default=32, minimum=16, maximum=128),
    Parameter("price_field", "string", default="close"),
)



BUILTIN_CATALOG: tuple[ComponentDescriptor, ...] = (
    _entry("finthesis/synthetic-bars", "dataset", "Deterministic 85-day synthetic fixture",
           "local", "SyntheticBars", ("snapshot", "ohlcv"),
           compatibility=Compatibility(provided_fields=_OHLCV, supported_assets=("BTC-USD",),
                                       calendars=("utc_daily",), data_license="MIT")),
    _entry("finthesis/local-bars", "dataset",
           "Offline CSV/optional Parquet daily OHLCV; explicit calendar and availability",
           "local", "FileBars", ("snapshot", "ohlcv"),
           (*_FILE_PARAMS, _required("price_unit"),
            Parameter("calendar", "object", "Optional explicit session calendar; runtime converts record")),
           optional_dependencies=("pandas (Parquet)", "pyarrow or fastparquet (Parquet)"),
           resources=ResourceHints(local_files_required=True),
           compatibility=Compatibility(provided_fields=_OHLCV, calendar_parameter="calendar", calendars=("utc_daily",),
                                       data_license_parameter="license", delivery_delay_parameter="delivery_delay")),
    _entry("finthesis/legacy-btc-cache", "dataset", "Validate an explicitly supplied local BTC OHLCV cache",
           "legacy_btc", "LegacyBTCBars", ("snapshot", "ohlcv"), _FILE_PARAMS,
           dependencies=("pandas", "numpy"), resources=ResourceHints(local_files_required=True),
           compatibility=Compatibility(provided_fields=_OHLCV, supported_assets=("BTC-USD",),
                                       calendars=("utc_daily",), data_license_parameter="license", delivery_delay_parameter="delivery_delay")),
    _entry("technical/lagged-return", "feature", "Lagged simple close return", "technical", "LaggedReturn",
           _FEATURE_CAPS, (_window(1, "lag"),),
           compatibility=Compatibility(required_fields=("close",), provided_fields=("lagged_return",))),
    _entry("technical/sma", "feature", "Simple moving average of close", "technical", "SMA",
           _FEATURE_CAPS, (_window(20),),
           compatibility=Compatibility(required_fields=("close",), provided_fields=("sma",))),
    _entry("technical/ema", "feature", "Exponential moving average of close", "technical", "EMA",
           _FEATURE_CAPS, (_window(20),),
           compatibility=Compatibility(required_fields=("close",), provided_fields=("ema",))),
    _entry("technical/macd", "feature", "Moving average convergence/divergence", "technical", "MACD",
           _FEATURE_CAPS, (_window(12, "fast_window"), _window(26, "slow_window"),
                           _window(9, "signal_window")),
           compatibility=Compatibility(required_fields=("close",),
                                       provided_fields=("macd", "macd_signal", "macd_histogram"),
                                       parameter_less_than=(("fast_window", "slow_window"),))),
    _entry("technical/rsi", "feature", "Wilder relative strength index", "technical", "RSI",
           _FEATURE_CAPS, (_window(14),),
           compatibility=Compatibility(required_fields=("close",), provided_fields=("rsi",))),
    _entry("technical/volume-sma", "feature", "Rolling mean volume", "technical", "VolumeSMA",
           _FEATURE_CAPS, (_window(20),),
           compatibility=Compatibility(required_fields=("volume",), provided_fields=("volume", "volume_sma"))),
    _entry("finthesis/log-return", "task", "Close-to-close log-price return", "returns", "LogReturnTask",
           ("point", "utc_day", "session"), compatibility=_LOG_RETURN),
    _entry("finthesis/log-return-quantiles", "task", "Quantiles of close-to-close log-price return",
           "returns", "QuantileLogReturnTask", ("quantile", "utc_day", "session"),
           compatibility=Compatibility(task_outputs=("quantile",), horizon_units=("utc_day", "session"))),
    _entry("finthesis/direction-up", "task", "Probability of a strictly positive close-to-close price return",
           "direction", "DirectionUpTask", ("probability", "utc_day", "session"), compatibility=_DIRECTION),
    _entry("finthesis/persistence", "model", "Zero log-return or neutral direction baseline",
           "baselines", "Persistence", ("point", "probability", "inference-only"),
           compatibility=Compatibility(task_outputs=("point", "probability"),
                                       supported_tasks=_MODEL_TASKS, checkpoint="forbidden")),
    _entry("finthesis/historical-mean", "model", "Per-asset mean settled target",
           "baselines", "HistoricalMean", _TRAIN_CAPS, compatibility=_MODEL_COMPAT),
    _entry("finthesis/random-forest", "model", "Fixed seeded sklearn forest on explicit feature vectors",
           "random_forest", "RandomForest", _TRAIN_CAPS,
           (Parameter("feature_fields", "array", required=True, item_type="string"),
            Parameter("seed", "integer", default=42, minimum=0, maximum=2**32-1)),
           dependencies=("scikit-learn==1.6.1",),
           compatibility=Compatibility(task_outputs=("point", "probability"), supported_tasks=_MODEL_TASKS,
                                       fields_parameter="feature_fields", checkpoint="required")),
    _entry("finthesis/chronos2-zero-shot", "model", "Pinned local Chronos-2-Synth zero-shot returns",
           "chronos", "Chronos2ZeroShot", ("point", "quantile", "inference-only", "sequence-context"),
           _CHRONOS_PARAMS, dependencies=_CHRONOS_DEPS, resources=ResourceHints(memory_mb=2048, local_files_required=True),
           compatibility=Compatibility(required_fields=("close",), task_outputs=("point", "quantile"),
                                       supported_tasks=_CHRONOS_TASKS, horizon_units=("utc_day",), checkpoint="forbidden")),
    _entry("finthesis/chronos2-lora", "model", "Pinned local Chronos-2-Synth train-only CPU LoRA",
           "chronos", "Chronos2LoRA", ("point", "quantile", "trainable", "sequence-context"),
           _CHRONOS_PARAMS + (
               Parameter("steps", "integer", default=4, minimum=1, maximum=64),
               Parameter("batch_size", "integer", default=1, minimum=1, maximum=4),
               Parameter("learning_rate", "number", default=1e-5, exclusive_minimum=0, maximum=.001),
               Parameter("seed", "integer", default=42, minimum=0, maximum=2**32-1),
               Parameter("max_seconds", "integer", default=120, minimum=1, maximum=600),
           ), dependencies=_CHRONOS_DEPS, resources=ResourceHints(memory_mb=4096, local_files_required=True),
           compatibility=Compatibility(required_fields=("close",), task_outputs=("point", "quantile"),
                                       supported_tasks=_CHRONOS_TASKS, horizon_units=("utc_day",), checkpoint="required")),
    _entry("finthesis/chronos-bolt-tiny", "model",
           "Pinned offline Chronos-Bolt Tiny median close forecast; log-return point inference",
           "optional.chronos_bolt", "ChronosBoltTiny", ("point", "inference-only", "sequence-context", "optional"),
           (_required("checkpoint_path", "Explicit local pinned checkpoint directory; no auto-download"),
            Parameter("context_length", "integer", default=64, minimum=16, maximum=2048)),
           dependencies=("chronos-forecasting==2.3.2", "torch==2.6.0", "transformers==4.57.6",
                         "accelerate==1.12.0", "huggingface-hub==0.36.0", "safetensors==0.6.2"),
           resources=ResourceHints(memory_mb=2048, local_files_required=True),
           compatibility=Compatibility(required_fields=("close",), task_outputs=("point",),
                                       supported_tasks=("finthesis/log-return",), horizon_units=("utc_day",),
                                       checkpoint="forbidden")),
    _entry("reference/cash", "strategy", "Always target cash", "reference", "Cash",
           _STRATEGY_CAPS, (_ASSET_PARAM,), compatibility=Compatibility(asset_parameter="asset")),
    _entry("reference/buy-and-hold", "strategy", "Always target a long position", "reference", "BuyAndHold",
           _STRATEGY_CAPS, (_ASSET_PARAM,), compatibility=Compatibility(asset_parameter="asset")),
    _entry("reference/sma-long-cash", "strategy", "Close versus trailing SMA", "reference", "SMALongCash",
           _STRATEGY_CAPS, (_ASSET_PARAM, _window(20),
                            Parameter("threshold", "number", default=0.0, minimum=0)),
           compatibility=Compatibility(required_fields=("close", "sma"), asset_parameter="asset",
                                       feature_parameter_matches=(("sma", "window", "window"),))),
    _entry("reference/return-errors", "evaluator", "Log-return forecast MAE and RMSE",
           "reference", "ReturnErrors", _EVAL_CAPS,
           compatibility=Compatibility(task_outputs=("point",), supported_tasks=("finthesis/log-return",), evidence_kinds=("forecast",),
                                       metrics=(("mae", "lower"), ("rmse", "lower")))),
    _entry("reference/direction-scores", "evaluator", "Binary up-direction metrics",
           "reference", "DirectionScores", _EVAL_CAPS,
           (Parameter("threshold", "number", default=0.5, exclusive_minimum=0, exclusive_maximum=1),
            Parameter("epsilon", "number", default=1e-15, exclusive_minimum=2**-54, exclusive_maximum=0.5)),
           compatibility=Compatibility(task_outputs=("probability",), supported_tasks=("finthesis/direction-up",), evidence_kinds=("forecast",),
                                       metrics=(("direction_accuracy", "higher"), ("brier", "lower"),
                                                ("log_loss", "lower")))),
    _entry("reference/quantile-scores", "evaluator", "Frozen-grid quantile log-return metrics",
           "quantile", "QuantileScores", _EVAL_CAPS,
           (Parameter("quantile_levels", "array", required=True, item_type="number"),
            Parameter("coverage_bounds", "array", required=True, item_type="number")),
           compatibility=Compatibility(task_outputs=("quantile",),
                                       supported_tasks=("finthesis/log-return-quantiles",), evidence_kinds=("forecast",),
                                       metrics=(("mean_pinball","lower"),("approx_crps","lower"),
                                                ("coverage_error","lower")))),
    _entry("reference/portfolio-scores", "evaluator", "Simulated net-equity metrics",
           "reference", "PortfolioScores", _EVAL_CAPS, (_required("period"), _required("currency")),
           compatibility=Compatibility(evidence_kinds=("portfolio",), currency_parameter="currency",
                                       metrics=(("total_return", "higher"), ("volatility", "lower"),
                                                ("max_drawdown", "lower"), ("turnover", "lower"),
                                                ("costs", "lower")))),
)


# Opt-in external-data extension. Keep default offline catalog unchanged.
# This declaration contains no credentials and discovery cannot initiate capture.
ALPACA_CAPTURED_BARS = ComponentDescriptor(
    ComponentManifest("finthesis/alpaca-captured-bars", "dataset", "0.1.0",
                      "Locally captured Alpaca raw daily bars, not historical vintages",
                      "MIT", ("snapshot", "ohlcv", "explicit-network-capture"), network_required=False),
    "finthesis.components.datasets.market_provider:AlpacaCapturedBars",
    (_required("cache_dir", "Private local cache, excluded from public repositories"),
     _required("account_namespace", "Opaque nonsecret account-specific cache namespace"),
     _required("feed", "Explicit entitlement: iex or sip"),
     Parameter("calendar", "object", required=True),
     Parameter("rights_confirmed", "boolean", default=False),
     Parameter("network_enabled", "boolean", default=False),
     Parameter("corporate_action_policy", "string", default="raw_price_only"),
     Parameter("timeout_seconds", "number", default=10, exclusive_minimum=0, maximum=60),
     Parameter("max_pages", "integer", default=100, minimum=1, maximum=1000)),
    resources=ResourceHints(local_files_required=True),
    compatibility=Compatibility(provided_fields=_OHLCV, calendar_parameter="calendar",
                                calendars=("alpaca_ny_day_end",),
                                data_license="LicenseRef-Alpaca-Restricted"),
)


def builtin_registry() -> Registry:
    """Create an independent registry of reviewed, static reference entries."""
    return Registry(BUILTIN_CATALOG)


# Test evidence is supplied by a trusted, explicitly selected test runner.
# Discovery never imports entry_point strings, probes dependencies or runs code.


@dataclass(frozen=True)
class CatalogCheck:
    """A local test outcome, not certification or execution permission."""

    id: str
    version: str
    status: Literal["passed", "failed"]
    evidence: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (self.id, self.version)):
            raise ValueError("Explicit component ID and version required")
        if self.status not in ("passed", "failed"):
            raise ValueError("Unknown conformance result")
        if not isinstance(self.evidence, str) or not self.evidence.strip():
            raise ValueError("Explicit test evidence required")


def catalog_health(registry: Registry, checks: Iterable[CatalogCheck] = ()) -> tuple[dict[str, object], ...]:
    """Join discovery with exact-version test evidence, defaulting to untested.

    Outcomes describe the tested fixture/environment, not all capabilities or
    permission to use the component. Unknown/stale evidence is rejected.
    """
    by_id: dict[str, CatalogCheck] = {}
    for check in checks:
        if not isinstance(check, CatalogCheck):
            raise ValueError("Expected CatalogCheck")
        registry.lookup(check.id, version=check.version)
        if check.id in by_id:
            raise ValueError("Duplicate conformance result")
        by_id[check.id] = check
    return tuple(
        {**entry, "conformance": {
            "status": by_id[entry["id"]].status if entry["id"] in by_id else "untested",
            "evidence": by_id[entry["id"]].evidence if entry["id"] in by_id else None,
        }}
        for entry in registry.discover()
    )
