"""Reference forecasts frozen at the historical cutoff for fair holdout comparison."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .boosted import split_settled

@dataclass
class Reference:
    name: str
    horizon: int
    estimate: object
    radius: float
    metadata: dict

    @property
    def version(self): return self.name+"-frozen-v1"
    def predict(self,features,close):
        values=np.asarray(close,dtype=float)
        lr=np.asarray(self.estimate(features.index),dtype=float)
        if not np.isfinite(lr).all(): raise ValueError("Invalid reference prediction")
        return pd.DataFrame({"model":self.name,"model_version":self.version,"horizon":self.horizon,
                             "origin":features.index,"target_date":features.index+pd.Timedelta(days=self.horizon),
                             "origin_close":values,"forecast":values*np.exp(lr),"forecast_log_return":lr,
                             "probability_up":None,"lower":values*np.exp(lr-self.radius),
                             "upper":values*np.exp(lr+self.radius),"interval_level":.9,
                             "uncertainty_method":"held-out absolute log-return residual",
                             "probability_method":"Unavailable: point forecast only"})

def fit_reference(name,bars,ds,as_of,horizon):
    close=bars.Close
    split=split_settled(ds.labels,as_of)
    if name=="random_forest":
        from .random_forest import fit_random_forest
        return fit_random_forest(ds,as_of,horizon)
    if name=="persistence":
        from .persistence import frozen_estimate
    elif name=="moving_average":
        from .moving_average import frozen_estimate
    elif name=="lstm":
        from .lstm import _frozen_lstm as frozen_estimate
    elif name=="arima":
        from .arima import _frozen_arima as frozen_estimate
    else: raise ValueError("Unknown reference model")
    estimate=frozen_estimate(close,split)
    residual=abs(split.calibration.target_log_return-estimate(split.calibration.index))
    radius=float(np.quantile(residual,.90,method="higher"))
    return Reference(name,horizon,estimate,radius,
                     {"fit_cutoff":pd.Timestamp(as_of).isoformat(),"last_fit_target":split.fit.target_date.max().isoformat(),
                      "first_calibration_origin":split.calibration.index.min().isoformat(),
                      "last_calibration_target":split.calibration.target_date.max().isoformat(),
                      "fit_count":len(split.fit),"calibration_count":len(split.calibration),
                      "notice":"Frozen reference; no holdout model selection",**getattr(estimate,"metadata",{})})

