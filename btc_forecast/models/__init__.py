"""Model family implementations; legacy public constructors remain importable."""
from .persistence import Persistence
from .moving_average import MovingAverage
from .random_forest import RandomForest
from .arima import ARIMAForecaster
from .lstm import LSTMForecaster

def get_models(names,epochs=3,seed=42):
    options={"persistence":Persistence,"moving_average":MovingAverage,
             "random_forest":lambda:RandomForest(seed),
             "lstm":lambda:LSTMForecaster(epochs=epochs,seed=seed),
             "arima":ARIMAForecaster}
    try:
        return [options[n]() for n in names]
    except KeyError as error:
        raise ValueError(f"Unknown model: {error.args[0]}") from error
