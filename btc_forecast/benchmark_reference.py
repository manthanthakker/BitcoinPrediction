"""Reference forecasts frozen at the historical cutoff for fair holdout comparison."""
from dataclasses import dataclass
import os
import numpy as np
import pandas as pd
from .boosted import split_settled,fit_boosting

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
        from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
        grid=[{"max_depth":d,"n_estimators":n} for d,n in ((4,50),(8,100))]
        common=dict(random_state=42,n_jobs=1,min_samples_leaf=5)
        return fit_boosting(ds,as_of,horizon,name,lambda cfg:RandomForestRegressor(**common,**cfg),
                            lambda cfg:RandomForestClassifier(**common,**cfg),grid,"rf-research-frozen-v1")
    if name=="persistence":
        def estimate(index): return np.zeros(len(index))
    elif name=="moving_average":
        ma=close.rolling(7).mean()
        def estimate(index): return np.log(ma.loc[index].to_numpy()/close.loc[index].to_numpy())
    elif name=="lstm":
        estimate=_frozen_lstm(close,split)
    elif name=="arima":
        estimate=_frozen_arima(close,split)
    else: raise ValueError("Unknown reference model")
    residual=abs(split.calibration.target_log_return-estimate(split.calibration.index))
    radius=float(np.quantile(residual,.90,method="higher"))
    return Reference(name,horizon,estimate,radius,
                     {"fit_cutoff":pd.Timestamp(as_of).isoformat(),"last_fit_target":split.fit.target_date.max().isoformat(),
                      "first_calibration_origin":split.calibration.index.min().isoformat(),
                      "last_calibration_target":split.calibration.target_date.max().isoformat(),
                      "fit_count":len(split.fit),"calibration_count":len(split.calibration),
                      "notice":"Frozen reference; no holdout model selection",**getattr(estimate,"metadata",{})})

def _frozen_lstm(close,split):
    """One small temporal model fit per horizon; no holdout retraining."""
    from sklearn.preprocessing import StandardScaler
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS","0")
    os.environ.setdefault("TF_DETERMINISTIC_OPS","1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS","1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    log_ret=np.log(close).diff()
    cutoff=split.fit.target_date.max()
    x_scaler=StandardScaler().fit(log_ret.loc[:cutoff].dropna().to_numpy().reshape(-1,1))
    y_scaler=StandardScaler().fit(split.fit.target_log_return.to_numpy().reshape(-1,1))
    lookback=14
    def windows(index):
        batch=np.stack([log_ret.loc[:origin].iloc[-lookback:].to_numpy() for origin in index])
        if not np.isfinite(batch).all(): raise ValueError("LSTM history invalid")
        return x_scaler.transform(batch.reshape(-1,1)).reshape(-1,lookback,1)
    x=windows(split.fit.index);y=y_scaler.transform(split.fit.target_log_return.to_numpy().reshape(-1,1))
    model=tf.keras.Sequential([tf.keras.Input((lookback,1)),tf.keras.layers.LSTM(16),tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam",loss="mse")
    for _ in range(3):
        for start in range(0,len(x),64):
            model.train_on_batch(x[start:start+64],y[start:start+64])
    def estimate(index):
        pred=model(windows(index),training=False).numpy()
        return y_scaler.inverse_transform(pred).ravel()
    return estimate

def _frozen_arima(close,split):
    """Fixed parameters fit before calibration; extend the filtered state only."""
    from statsmodels.tsa.arima.model import ARIMA
    log_price=np.log(close).asfreq("D")
    cutoff=split.fit.target_date.max()
    # Same ARIMA specification, deterministic optimizer fallback on training-only data.
    import warnings
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    fit=None;optimizer=None
    for method in ("lbfgs","powell"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=ConvergenceWarning)
            candidate=ARIMA(log_price.loc[:cutoff],order=(2,1,0)).fit(method_kwargs={"method":method,"maxiter":400,"disp":0})
        if candidate.mle_retvals.get("converged",False):
            fit=candidate;optimizer=method;break
    if fit is None: raise ValueError("Frozen ARIMA fit failed to converge with both optimizers")
    horizon=int((split.fit.target_date.iloc[0]-split.fit.origin.iloc[0]).days)
    def estimate(index):
        state=fit;previous=cutoff;predictions=[]
        for origin in index:
            if origin<previous: raise ValueError("ARIMA origins must be chronological after fit date")
            if origin>previous:
                state=state.extend(log_price.loc[previous+pd.Timedelta(days=1):origin])
                previous=origin
            prediction=float(state.forecast(horizon).iloc[-1])-float(log_price.loc[origin])
            predictions.append(prediction)
        return np.asarray(predictions)
    estimate.metadata={"arima_order":[2,1,0],"optimizer":optimizer,"converged":True}
    return estimate
