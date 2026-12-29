"""As-of causal forecast features and explicit one-day target timestamps."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data import validate_ohlcv

FEATURES = ["close", "return_1", "return_7", "ma_7_ratio", "ma_30_ratio",
            "range_ratio", "volume_ratio_7"]
@dataclass(frozen=True)
class ForecastDataset:
    rows: pd.DataFrame
    latest: pd.DataFrame

def make_dataset(bars: pd.DataFrame) -> ForecastDataset:
    """All features are known only once the origin's UTC daily bar closes."""
    df = validate_ohlcv(bars)
    close = df.Close
    rows = pd.DataFrame(index=df.index)
    rows["close"] = close
    rows["return_1"] = close.pct_change(fill_method=None)
    rows["return_7"] = close.pct_change(7, fill_method=None)
    rows["ma_7_ratio"] = close / close.rolling(7).mean() - 1
    rows["ma_30_ratio"] = close / close.rolling(30).mean() - 1
    rows["range_ratio"] = (df.High - df.Low) / close
    rows["volume_ratio_7"] = df.Volume / df.Volume.rolling(7).mean().replace(0, np.nan) - 1
    rows["origin"] = rows.index
    rows["target_date"] = rows.index + pd.Timedelta(days=1)
    rows["target_price"] = close.shift(-1)
    rows["target_return"] = rows.target_price / close - 1
    rows["target_open"] = df.Open.shift(-1)
    eligible = rows.dropna(subset=FEATURES)
    if len(eligible) < 2 or eligible.index[-1] != df.index[-1]:
        raise ValueError("Insufficient valid feature history, need at least 31 daily bars")
    latest = eligible.iloc[[-1]][FEATURES + ["origin", "target_date"]].copy()
    supervised = eligible.dropna(subset=["target_price","target_return","target_open"]).copy()
    return ForecastDataset(supervised, latest)
