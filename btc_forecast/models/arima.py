"""ARIMA one-day and frozen multi-horizon forecasters."""
import numpy as np
import pandas as pd

class ARIMAForecaster:
    name="arima"
    version="arima-v1"
    def forecast(self,history,features=None):
        from statsmodels.tsa.arima.model import ARIMA
        values=np.log(history.Close.to_numpy())
        model=ARIMA(values,order=(2,1,0)).fit()
        return float(np.exp(model.forecast(1)[0]))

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
