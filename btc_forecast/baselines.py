"""Transparent one-day price baselines."""
class Persistence:
    name="persistence"
    version="persistence-v1"
    def forecast(self,history,features=None):
        return float(history.Close.iloc[-1])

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
