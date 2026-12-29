"""Comparable one-step forecasters fit only on supplied as-of history."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from .dataset import FEATURES, make_dataset
from .baselines import Persistence,MovingAverage
from .lstm import LSTMForecaster

class RandomForest:
    name="random_forest"
    version="random-forest-v1"
    def __init__(self,seed=42):
        self.seed=seed
        self.version=f'random-forest-v1-seed{seed}'
    def forecast(self,history,features=None):
        data=features if features is not None else make_dataset(history)
        model=RandomForestRegressor(n_estimators=50,min_samples_leaf=3,
                                    random_state=self.seed,n_jobs=1)
        model.fit(data.rows[FEATURES],data.rows.target_return)
        forecast_return=float(model.predict(data.latest[FEATURES])[0])
        return float(history.Close.iloc[-1]*(1+forecast_return))

class ARIMAForecaster:
    name="arima"
    version="arima-v1"
    def forecast(self,history,features=None):
        from statsmodels.tsa.arima.model import ARIMA
        values=np.log(history.Close.to_numpy())
        model=ARIMA(values,order=(2,1,0)).fit()
        return float(np.exp(model.forecast(1)[0]))

def get_models(names,epochs=3,seed=42):
    options={"persistence":Persistence,"moving_average":MovingAverage,
             "random_forest":lambda:RandomForest(seed),
             "lstm":lambda:LSTMForecaster(epochs=epochs,seed=seed),
             "arima":ARIMAForecaster}
    try:
        return [options[n]() for n in names]
    except KeyError as error:
        raise ValueError(f"Unknown model: {error.args[0]}") from error
