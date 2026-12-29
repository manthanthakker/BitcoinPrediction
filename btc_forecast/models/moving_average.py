"""Moving-average price baseline (legacy and frozen research)."""
import numpy as np

class MovingAverage:
    name="moving_average"
    version="moving-average-v1"
    def __init__(self,window=7):
        if window<1:
            raise ValueError("Window must be positive")
        self.window=window
        self.version=f'moving-average-v1-window{window}'
    def forecast(self,history,features=None):
        if len(history)<self.window:
            raise ValueError("Insufficient moving-average history")
        return float(history.Close.iloc[-self.window:].mean())

def frozen_estimate(close,split):
    ma=close.rolling(7).mean()
    def estimate(index): return np.log(ma.loc[index].to_numpy()/close.loc[index].to_numpy())
    return estimate
