"""Example trusted local plugin: custom mean-return model and mean bias scorer.

Not loaded unless explicitly requested: --plugin examples.research_plugin.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from btc_forecast.registry import ModelAdapter


@dataclass
class FittedMean:
    estimate: float
    metadata: dict


def fit(context,options):
    count=int(options.get("lookback",30))
    labels=context.dataset.labels.tail(count)
    if count<1 or labels.empty: raise ValueError("Invalid mean model history")
    return FittedMean(float(labels.target_log_return.mean()),{"label_count":len(labels)})


def predict(fitted,context):
    return pd.DataFrame({"forecast":[context.bars.Close.iloc[-1]*np.exp(fitted.estimate)],
                         "model_version":["example-mean-1"]})


def mean_bias(rows,bars,context):
    return {"metrics":{"mean_bias_usd":float((rows.forecast-rows.actual).mean())}}


def register(registries):
    registries.models.add("example-mean",ModelAdapter(fit,predict))
    registries.scorers.add("mean-bias",mean_bias)
