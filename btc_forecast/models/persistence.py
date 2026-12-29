"""Persistence price baseline (legacy and frozen research)."""
import numpy as np

class Persistence:
    name="persistence"
    version="persistence-v1"
    def forecast(self,history,features=None):
        return float(history.Close.iloc[-1])


def frozen_estimate(close,split):
    def estimate(index): return np.zeros(len(index))
    return estimate
