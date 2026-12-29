"""Generate a read-only forecast artifact with empirical error uncertainty."""
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import tempfile
import numpy as np
import pandas as pd
from .dataset import make_dataset
from .data import validate_ohlcv

def publish_forecasts(bars,models,predictions,path,min_residuals=20,level=.90):
    if not 0<level<1 or min_residuals<1:
        raise ValueError("Invalid calibration options")
    history=validate_ohlcv(bars)
    dataset=make_dataset(history)
    origin=history.index[-1]
    target=origin+pd.Timedelta(days=1)
    past=predictions.copy()
    past["target_date"]=pd.to_datetime(past.target_date,utc=True)
    past["origin"]=pd.to_datetime(past.origin,utc=True)
    if past.duplicated(["model","target_date"]).any():
        raise ValueError("Duplicate calibration observations")
    if (past.target_date>origin).any() or not (past.target_date-past.origin==pd.Timedelta(days=1)).all():
        raise ValueError("Calibration must contain settled one-day forecasts only")
    actual=past.target_date.map(history.Close)
    known_close=past.origin.map(history.Close)
    if actual.isna().any() or known_close.isna().any() or not np.allclose(actual,past.actual) or not np.allclose(known_close,past.origin_close):
        raise ValueError("Calibration actual prices disagree with provided history")
    if not np.isfinite(past[["actual","forecast"]].to_numpy()).all():
        raise ValueError("Nonfinite calibration prices")
    records=[]
    generated=datetime.now(timezone.utc).isoformat()
    for model in models:
        pred=float(model.forecast(history.copy(),dataset))
        if not np.isfinite(pred) or pred<=0:
            raise ValueError("Invalid model forecast")
        rows=past[(past.model==model.name)&(past.model_version==model.version)]
        errors=np.abs(rows.actual-rows.forecast).to_numpy()
        radius=float(np.quantile(errors,level,method="higher")) if len(errors)>=min_residuals else None
        records.append({"model":model.name,"model_version":model.version,
                        "origin":origin.isoformat(),"target_date":target.isoformat(),
                        "generated_at":generated,"forecast_usd":pred,
                        "lower_usd":None if radius is None else max(0.,pred-radius),
                        "upper_usd":None if radius is None else pred+radius,
                        "nominal_level":level,"calibration_count":len(errors),
                        "uncertainty_method":"Empirical absolute walk-forward errors; not guaranteed coverage"
                         if radius is not None else "Insufficient settled same-version residuals"})
    if not records:
        raise ValueError("No models selected")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps({"forecasts":records,"notice":"Research only; not financial advice"},indent=2,allow_nan=False)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".forecast-",suffix=".json")
    try:
        with os.fdopen(fd,"w") as handle: handle.write(payload)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return records
