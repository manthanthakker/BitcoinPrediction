import numpy as np
import pandas as pd

def bars(n=100):
    x = np.arange(n, dtype=float)
    close = 100 + .3*x + np.sin(x/3)
    return pd.DataFrame({"Open":close-.2, "High":close+1, "Low":close-1,
                         "Close":close, "Volume":1000+x},
                        index=pd.date_range("2022-01-01", periods=n, tz="UTC", freq="D"))
