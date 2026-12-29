"""Causal technical features at completed UTC daily bar close.

The daily bar label denotes its UTC day; features are available after that day
closes. Targets are kept separate from model input and may overlap for h=7.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data import validate_ohlcv

LAGS=(1,3,7,14,30)
TECHNICAL_FEATURES=tuple(
    [f"log_return_{lag}" for lag in LAGS]
    +[f"ma_ratio_{lag}" for lag in (7,14,30)]
    +[f"volatility_{lag}" for lag in (7,14,30)]
    +[f"volume_log_change_{lag}" for lag in (1,7,14)]
    +["rsi_14","macd_ratio","macd_signal_ratio","macd_histogram_ratio",
      "atr_14_ratio","range_ratio","body_ratio","volume_ma_ratio_7"]
)
HORIZONS=(1,7)

@dataclass(frozen=True)
class ResearchDataset:
    features: pd.DataFrame
    labels: pd.DataFrame
    close: pd.Series

    @property
    def feature_names(self):
        return tuple(self.features.columns)

def feature_frame(bars):
    frame=validate_ohlcv(bars)
    close=frame.Close
    log_price=np.log(close)
    ret=log_price.diff()
    feat=pd.DataFrame(index=frame.index)
    for lag in LAGS:
        feat[f"log_return_{lag}"]=log_price.diff(lag)
    for lag in (7,14,30):
        feat[f"ma_ratio_{lag}"]=close/close.rolling(lag).mean()-1
        feat[f"volatility_{lag}"]=ret.rolling(lag).std(ddof=0)
    log_volume=np.log1p(frame.Volume)
    for lag in (1,7,14):
        feat[f"volume_log_change_{lag}"]=log_volume.diff(lag)
    delta=close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    feat["rsi_14"]=(100*gain/(gain+loss)).where(gain+loss>0,50).where(gain.notna()&loss.notna())
    macd=close.ewm(span=12,adjust=False,min_periods=12).mean()-close.ewm(span=26,adjust=False,min_periods=26).mean()
    signal=macd.ewm(span=9,adjust=False,min_periods=9).mean()
    feat["macd_ratio"]=macd/close
    feat["macd_signal_ratio"]=signal/close
    feat["macd_histogram_ratio"]=(macd-signal)/close
    tr=pd.concat([frame.High-frame.Low,(frame.High-close.shift()).abs(),(frame.Low-close.shift()).abs()],axis=1).max(axis=1)
    feat["atr_14_ratio"]=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/close
    feat["range_ratio"]=(frame.High-frame.Low)/close
    feat["body_ratio"]=(close-frame.Open)/close
    feat["volume_ma_ratio_7"]=(frame.Volume+1)/(frame.Volume.rolling(7).mean()+1)-1
    feat=feat.loc[:,TECHNICAL_FEATURES].dropna()
    if feat.empty or not np.isfinite(feat.to_numpy()).all():
        raise ValueError("Insufficient or invalid technical feature history")
    return feat

def make_research_dataset(bars,horizon=1):
    if horizon not in HORIZONS:
        raise ValueError("Supported horizons are 1 and 7 UTC days")
    bars=validate_ohlcv(bars)
    feat=feature_frame(bars)
    close=bars.Close
    log_return=np.log(close).diff()
    labels=pd.DataFrame(index=feat.index)
    labels["origin"]=labels.index
    labels["target_date"]=labels.index+pd.Timedelta(days=horizon)
    labels["origin_close"]=close
    labels["target_close"]=close.shift(-horizon)
    labels["target_open"]=bars.Open.shift(-1)
    labels["target_log_return"]=np.log(close.shift(-horizon)/close)
    labels["realized_volatility"]=np.sqrt(log_return.pow(2).rolling(horizon).sum().shift(-horizon))
    labels=labels.dropna()
    labels["target_up"]=(labels.target_log_return>0).astype(int)
    if labels.empty:
        raise ValueError("Insufficient settled labels")
    return ResearchDataset(feat,labels,close.loc[feat.index])
