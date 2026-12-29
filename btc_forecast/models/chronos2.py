"""Synthetic-only Chronos-2 zero-shot adapter; local CPU, no network at inference."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd
from ..data import validate_ohlcv
from ..technical import HORIZONS

MODEL_ID="autogluon/chronos-2-synth"
REVISION="3607918a9fd027d5c465d8213e46b98e2c041cea"
VERSION="2.3.2"
WEIGHTS_SHA256="920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e"
CONFIG_SHA256="01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37"
CONTEXT=128
QUANTILES=[.1,.5,.9]


def horizon_returns(bars,horizon):
    """Historical rolling h-day log return; future endpoint t+h equals return from t."""
    if horizon not in HORIZONS: raise ValueError("Unsupported horizon")
    return np.log(bars.Close).diff(horizon).dropna()


class LocalChronos2:
    def __init__(self,download=False,pipeline=None,threads=4,checkpoint=None):
        try:
            import torch
            from chronos import Chronos2Pipeline
        except ImportError as exc:
            raise RuntimeError("Install optional requirements-chronos2.txt and CPU torch") from exc
        torch.set_num_threads(threads)
        start=perf_counter()
        if checkpoint is not None:
            from pathlib import Path
            import hashlib
            checkpoint=Path(checkpoint)
            for file,expected in [("config.json",CONFIG_SHA256),("model.safetensors",WEIGHTS_SHA256)]:
                with (checkpoint/file).open("rb") as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                        raise ValueError("Chronos-2 local checkpoint checksum mismatch")
            if download: raise ValueError("Cannot download from a private local checkpoint")
        self.pipeline=pipeline if pipeline is not None else Chronos2Pipeline.from_pretrained(
            str(checkpoint) if checkpoint is not None else MODEL_ID,
            **({} if checkpoint is not None else {"revision":REVISION}),device_map="cpu",torch_dtype=torch.float32,
            local_files_only=not download,use_safetensors=True,trust_remote_code=False,token=False)
        self.load_seconds=perf_counter()-start
        self.torch=torch

    def quantiles(self,contexts,horizon):
        items=[self.torch.as_tensor(x,dtype=self.torch.float32) if not isinstance(x,dict) else x for x in contexts]
        with self.torch.inference_mode():
            q,_=self.pipeline.predict_quantiles(items,prediction_length=horizon,
                quantile_levels=QUANTILES,context_length=CONTEXT,cross_learning=False,batch_size=16)
        result=[]
        for t in q:
            arr=t.detach().cpu().numpy()
            if arr.shape!=(1,horizon,len(QUANTILES)): raise ValueError("Expected univariate quantile target")
            result.append(arr[0])
        return np.stack(result)


@dataclass
class FittedChronos2:
    returns: pd.Series
    horizon: int
    backend: object
    metadata: dict
    name: str="chronos2"
    version: str=f"chronos2-synth-{REVISION[:12]}-{VERSION}"
    covariates: pd.DataFrame | None=None
    uncertainty_method: str="Chronos-2 rolling h-day return q10/q50/q90; nominal 80%"

    def contexts(self,origins):
        items=[]
        for origin in origins:
            values=self.returns.loc[:origin].iloc[-CONTEXT:]
            if self.covariates is not None:
                # Last contiguous context ending at origin; no future_covariates key.
                cov=self.covariates.reindex(values.index)
                if not np.isfinite(cov.to_numpy(dtype=float)).all():
                    raise ValueError("Missing as-of covariate history")
                item={"target":values.to_numpy(dtype=np.float32),"past_covariates":{
                    name:cov[name].to_numpy(dtype=np.float32) for name in cov.columns}}
            else: item=values.to_numpy(dtype=float)
            if len(values)<30 or not np.isfinite(values).all():
                raise ValueError("Insufficient or invalid Chronos-2 historical context")
            items.append(item)
        return items

    def predict(self,features,close):
        origins=pd.DatetimeIndex(features.index);prices=np.asarray(close,dtype=float);rows=[]
        for offset in range(0,len(origins),16):
            batch=origins[offset:offset+16]
            tick=perf_counter()
            q=np.asarray(self.backend.quantiles(self.contexts(batch),self.horizon),dtype=float)
            elapsed=perf_counter()-tick
            if q.shape!=(len(batch),self.horizon,3) or not np.isfinite(q).all():
                raise ValueError("Invalid Chronos-2 quantile shape or values")
            for i,origin in enumerate(batch):
                lo,med,hi=q[i,-1]
                if not lo<=med<=hi: raise ValueError("Crossed Chronos-2 quantiles")
                price=prices[offset+i];low,forecast,high=price*np.exp([lo,med,hi])
                if not np.isfinite([low,forecast,high]).all() or low<=0: raise ValueError("Invalid price quantiles")
                rows.append(dict(model=self.name,model_version=self.version,horizon=self.horizon,
                    origin=origin,target_date=origin+pd.Timedelta(days=self.horizon),origin_close=price,
                    forecast=forecast,forecast_log_return=med,probability_up=None,lower=low,upper=high,
                    interval_level=.8,uncertainty_method=self.uncertainty_method,
                    probability_method="Unavailable: quantiles are not direction probabilities",
                    inference_seconds_per_origin=elapsed/len(batch)))
        return pd.DataFrame(rows)


def fit_chronos2(bars,as_of,horizon,backend=None):
    frame=validate_ohlcv(bars)
    if as_of not in frame.index: raise ValueError("Chronos-2 cutoff missing from cache")
    return FittedChronos2(horizon_returns(frame,horizon),horizon,backend if backend is not None else LocalChronos2(),
        {"fit_cutoff":pd.Timestamp(as_of).isoformat(),"zero_shot":True,"checkpoint":MODEL_ID,"revision":REVISION,
         "pretraining":"Only synthetic univariate/multivariate data according to official model card",
         "target":"rolling h-day log return; forecast terminal h step, not sum of marginal quantiles",
         "context_limit":CONTEXT,"interval_level":.8,"paid_inference":False})
