"""Explicit registries for trusted local research extensions (no dynamic config imports)."""
from dataclasses import dataclass, field
from typing import Callable
import importlib
import re

from .data import read_cache
from .external_data import load_cached
from .features import csv_feature_block, external_feature_block

IDENTIFIER=re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,79}$")


class Registry:
    def __init__(self):
        self._items={}

    def add(self,name,item):
        if not isinstance(name,str) or not IDENTIFIER.fullmatch(name) or name in self._items:
            raise ValueError(f"Invalid or duplicate registry name: {name}")
        self._items[name]=item

    def get(self,name):
        if name not in self._items:
            raise ValueError(f"Unknown plugin: {name}; available: {', '.join(self.names())}")
        return self._items[name]

    def names(self):
        return tuple(sorted(self._items))


@dataclass(frozen=True)
class DataSnapshot:
    bars: object
    provenance: dict


@dataclass(frozen=True)
class FitContext:
    bars: object
    dataset: object
    cutoff: object
    horizon: int


@dataclass(frozen=True)
class ModelAdapter:
    """Fit(CutoffContext, options) -> fitted; predict(fitted, origin-context) -> frame.

    Custom adapters receive only historical data in both fit and single-origin
    predict. Built-in audited reference adapters retain their internal causal
    slicing and use efficient batch forecasts.
    """
    fit: Callable
    predict: Callable
    accepts_external: bool = False


@dataclass
class Registries:
    data: Registry=field(default_factory=Registry)
    features: Registry=field(default_factory=Registry)
    models: Registry=field(default_factory=Registry)
    scorers: Registry=field(default_factory=Registry)
    trusted_plugins: list=field(default_factory=list)

    def load_trusted_module(self,module):
        # Deliberately only from explicit CLI option, not untrusted experiment JSON.
        mod=importlib.import_module(module)
        mod.register(self)
        import hashlib
        from pathlib import Path
        file=getattr(mod,"__file__",None)
        self.trusted_plugins.append({"module":module,"sha256":hashlib.sha256(Path(file).read_bytes()).hexdigest() if file else None})


def _csv_data(options):
    import hashlib
    from pathlib import Path
    path=Path(options["path"])
    return DataSnapshot(read_cache(path),{"provider":"csv","source":options["source"],
                                         "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})


def _cached_external_price(options):
    key=options["key"]
    frame,manifest=load_cached(key,options["root"],options.get("start"),options.get("end"),
                               allow_gaps=options.get("allow_gaps",False))
    return DataSnapshot(frame.rename(columns=str.capitalize),
                        {"provider":"external-cache","source":key,"sha256":manifest["processed"]["sha256"],
                         "coverage":[manifest["requested_start"],manifest["requested_end_exclusive"]]})


def _csv_features(options):
    return csv_feature_block(**options)


def _cached_features(options):
    return external_feature_block(**options)


@dataclass(frozen=True)
class BuiltinAdapter:
    name: str
    accepts_external: bool

    def fit_batch(self,context,options):
        if options:
            raise ValueError("Built-in frozen model configs are fixed; register a new adapter for other hyperparameters")
        from .benchmark import _fit
        return _fit(self.name,context.bars,context.dataset,context.cutoff,context.horizon)

    def predict_batch(self,fitted,features,close):
        return fitted.predict(features,close)


def _forecast_scorer(rows,bars,context):
    from .benchmark import score_predictions
    return {"metrics":score_predictions(rows)}


def _paper_scorer(rows,bars,context):
    from .research_paper import simulate_horizon
    curve,summary=simulate_horizon(bars,rows,context["holdout_start"],context["horizon"],
                                   context["fee_bps"],context["slippage_bps"])
    return {"paper":summary,"equity":curve}


def default_registries():
    from .benchmark import MODELS
    result=Registries()
    result.data.add("csv",_csv_data)
    result.data.add("external-cache",_cached_external_price)
    result.features.add("csv",_csv_features)
    result.features.add("external-cache",_cached_features)
    for name in MODELS:
        result.models.add(name,BuiltinAdapter(name,name in {"random_forest","xgboost","lightgbm"}))
    from .models.chronos2_lora import Chronos2Adapter,Chronos2LoRAAdapter,Chronos2MultivariateAdapter
    result.models.add("chronos2",Chronos2Adapter("chronos2",False))
    result.models.add("chronos2_lora",Chronos2LoRAAdapter("chronos2_lora",False))
    result.models.add("chronos2_lora_multivariate",Chronos2MultivariateAdapter("chronos2_lora_multivariate",True))
    from .models.chronos3 import Chronos3Adapter
    result.models.add("chronos3",Chronos3Adapter("chronos3",False))
    from .models.chronos2_ablation import Chronos2AblationAdapter
    result.models.add("chronos2_ablation",Chronos2AblationAdapter("chronos2_ablation",True))
    result.scorers.add("forecast",_forecast_scorer)
    result.scorers.add("paper",_paper_scorer)
    return result
