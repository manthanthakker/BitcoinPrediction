"""Expanding-window, one-step-ahead evaluation on a common set of origins."""
import numpy as np
import pandas as pd
from .data import validate_ohlcv
from .dataset import make_dataset

def walk_forward(bars, models, min_train=60, max_origins=30, step=1):
    if min_train<31 or max_origins<1 or step<1:
        raise ValueError("Need min_train >= 31 and positive max_origins/step")
    bars=validate_ohlcv(bars)
    if len(bars)<=min_train:
        raise ValueError("Not enough historical bars for holdout")
    models=list(models)
    if not models or len({m.name for m in models})!=len(models):
        raise ValueError("Select distinct models")
    origins=list(range(min_train-1,len(bars)-1,step))[-max_origins:]
    rows=[]
    for position in origins:
        history=bars.iloc[:position+1].copy()
        # Features/targets recalculated on history only. All labeled rows end at origin.
        dataset=make_dataset(history)
        origin=history.index[-1]
        target_date=bars.index[position+1]
        for model in models:
            forecast=float(model.forecast(history.copy(),dataset))
            if not np.isfinite(forecast) or forecast<=0:
                raise ValueError(f"{model.name} returned invalid price at {origin}")
            rows.append({"model":model.name,"model_version":model.version,
                         "origin":origin,"target_date":target_date,
                         "origin_close":float(history.Close.iloc[-1]),
                         "actual_open":float(bars.Open.iloc[position+1]),
                         "actual":float(bars.Close.iloc[position+1]),
                         "forecast":forecast,"train_bars":len(history)})
    return pd.DataFrame(rows)

def metrics(predictions):
    required={"model","origin","target_date","actual","forecast","origin_close"}
    if predictions.empty or not required.issubset(predictions.columns):
        raise ValueError("Missing predictions")
    if predictions.duplicated(["model","target_date"]).any():
        raise ValueError("Duplicate forecast timestamps")
    dates=[tuple(group.sort_values("target_date").target_date) for _,group in predictions.groupby("model")]
    if len(set(dates))!=1:
        raise ValueError("Models must share exactly the same test dates")
    rows=[]
    for name,g in predictions.groupby("model",sort=True):
        errors=g.forecast-g.actual
        direction=np.sign(g.forecast-g.origin_close)==np.sign(g.actual-g.origin_close)
        rows.append({"model":name,"count":len(g),"mae_usd":float(np.abs(errors).mean()),
                     "rmse_usd":float(np.sqrt(np.mean(errors**2))),
                     "directional_accuracy":float(direction.mean())})
    return pd.DataFrame(rows).sort_values("rmse_usd").reset_index(drop=True)
