"""Historical GARCH(1,1) risk ranges, conditional on completed daily closes."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm
from ..data import validate_ohlcv
from ..technical import HORIZONS

RISK_LEVEL=.90

def _arch_model(history):
    from arch import arch_model
    returns=100*np.log(history.Close).diff().dropna()
    if len(returns)<90 or float(returns.std())<=1e-8:
        raise ValueError("GARCH needs at least 90 nonconstant return observations")
    return arch_model(returns,mean="Zero",vol="GARCH",p=1,q=1,dist="normal",rescale=False)

@dataclass
class FittedGARCH:
    bars: pd.DataFrame
    horizon: int
    as_of: pd.Timestamp
    params: object
    metadata: dict
    name: str="garch"
    version: str="garch-1-1-zero-mean-normal-v1"

    def predict(self,features,close):
        rows=[]
        for origin,value in zip(features.index,np.asarray(close,dtype=float)):
            if origin<self.as_of: raise ValueError("Cannot predict an origin before parameter fit cutoff")
            history=self.bars.loc[:origin]
            result=_arch_model(history).fix(self.params)
            variance=result.forecast(horizon=self.horizon,reindex=False).variance.iloc[-1].to_numpy()
            if not np.isfinite(variance).all() or (variance<0).any():
                raise ValueError("Invalid GARCH conditional variance")
            sigma=float(np.sqrt(variance.sum())/100)
            radius=float(norm.ppf((1+RISK_LEVEL)/2)*sigma)
            rows.append({"model":self.name,"model_version":self.version,"horizon":self.horizon,
                         "origin":origin,"target_date":origin+pd.Timedelta(days=self.horizon),
                         "origin_close":value,"forecast":value,"forecast_log_return":0.,
                         "probability_up":None,"predicted_volatility":sigma,
                         "lower":float(value*np.exp(-radius)),"upper":float(value*np.exp(radius)),
                         "interval_level":RISK_LEVEL,"uncertainty_method":"GARCH normal zero-mean cumulative volatility risk range",
                         "probability_method":"Unavailable: volatility model, not direction classifier"})
        return pd.DataFrame(rows)

def fit_garch(bars,as_of,horizon):
    if horizon not in HORIZONS: raise ValueError("Unsupported GARCH horizon")
    frame=validate_ohlcv(bars)
    history=frame.loc[:as_of]
    if history.empty or history.index[-1]!=as_of: raise ValueError("GARCH cutoff must be an observed completed bar")
    fit=_arch_model(history).fit(disp="off",show_warning=False,options={"maxiter":500})
    if fit.convergence_flag!=0:
        raise ValueError(f"GARCH optimizer did not converge (code {fit.convergence_flag})")
    if not np.isfinite(fit.params.to_numpy()).all(): raise ValueError("Invalid GARCH parameters")
    return FittedGARCH(frame,horizon,as_of,fit.params,
                       {"fit_cutoff":as_of.isoformat(),"train_returns":len(history)-1,
                        "parameters":{k:float(v) for k,v in fit.params.items()},
                        "notice":"Conditional variance and normal risk range; heavy tails and changing volatility can violate nominal coverage"})

def risk_metrics(predictions):
    if predictions.empty: raise ValueError("No risk forecasts")
    required={"predicted_volatility","realized_volatility","actual","lower","upper"}
    if not required.issubset(predictions): raise ValueError("Missing risk evaluation fields")
    errors=predictions.predicted_volatility-predictions.realized_volatility
    return {"volatility_mae":float(errors.abs().mean()),
            "volatility_rmse":float(np.sqrt(errors.pow(2).mean())),
            "interval_coverage":float(predictions.actual.between(predictions.lower,predictions.upper).mean())}
