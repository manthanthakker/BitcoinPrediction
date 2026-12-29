"""Optional, local CPU zero-shot Chronos-Bolt quantile forecasts.

Pinned model revision published 2024-11-28; exact pretraining corpus cutoff unknown.
Use only completed historical context. No hosted inference API.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd
from ..data import validate_ohlcv
from ..technical import HORIZONS

MODEL_ID="amazon/chronos-bolt-tiny"
REVISION="f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f"
REVISION_DATE=pd.Timestamp("2024-11-28",tz="UTC")
CONTEXT=512
QUANTILES=[.1,.5,.9]

class LocalChronos:
    def __init__(self,download=False):
        try:
            import torch
            from chronos import ChronosBoltPipeline
        except ImportError as exc:
            raise RuntimeError("Install optional pinned requirements-chronos.txt and CPU torch first") from exc
        torch.set_num_threads(1)
        start=perf_counter()
        try:
            self.pipeline=ChronosBoltPipeline.from_pretrained(
                MODEL_ID,revision=REVISION,device_map="cpu",torch_dtype=torch.float32,
                local_files_only=not download,use_safetensors=True,trust_remote_code=False,token=False)
        except OSError as exc:
            raise RuntimeError("Pinned Chronos checkpoint is not cached; explicitly run prepare-chronos") from exc
        self.load_seconds=perf_counter()-start
        self.torch=torch

    def quantiles(self,contexts,horizon):
        tensors=[self.torch.as_tensor(x,dtype=self.torch.float32) for x in contexts]
        with self.torch.inference_mode():
            q,_=self.pipeline.predict_quantiles(tensors,prediction_length=horizon,quantile_levels=QUANTILES)
        return q.detach().cpu().numpy()

@dataclass
class FittedChronos:
    bars: pd.DataFrame
    horizon: int
    backend: object
    metadata: dict
    name: str="chronos"
    version: str=f"chronos-bolt-tiny-{REVISION[:12]}-1.5.3"

    def predict(self,features,close):
        origins=features.index
        prices=np.asarray(close,dtype=float)
        out=[]
        for start in range(0,len(origins),16):
            batch=origins[start:start+16]
            contexts=[self.bars.loc[:origin].Close.iloc[-CONTEXT:].to_numpy(dtype=float) for origin in batch]
            if any(len(c)<30 for c in contexts): raise ValueError("Insufficient Chronos context")
            tick=perf_counter()
            q=np.asarray(self.backend.quantiles(contexts,self.horizon),dtype=float)
            elapsed=perf_counter()-tick
            if q.shape!=(len(contexts),self.horizon,3) or not np.isfinite(q).all():
                raise ValueError("Invalid Chronos quantile output")
            for i,origin in enumerate(batch):
                lower,median,upper=q[i,-1]
                value=prices[start+i]
                if not 0<lower<=median<=upper:
                    raise ValueError("Nonpositive or crossed Chronos quantiles")
                out.append({"model":self.name,"model_version":self.version,"horizon":self.horizon,
                             "origin":origin,"target_date":origin+pd.Timedelta(days=self.horizon),
                             "origin_close":value,"forecast":float(median),
                             "forecast_log_return":float(np.log(median/value)),"probability_up":None,
                             "lower":float(lower),"upper":float(upper),"interval_level":.8,
                             "uncertainty_method":"Chronos-Bolt q10/q50/q90, nominal 80%, not locally calibrated",
                             "probability_method":"Unavailable: quantiles are not a calibrated direction probability",
                             "inference_seconds_per_origin":elapsed/len(batch),
                             "training_overlap":"unknown for pre-revision data" if origin<=REVISION_DATE
                              else "post pinned revision; exact pretraining corpus not disclosed"})
        return pd.DataFrame(out)

def fit_chronos(bars,as_of,horizon,backend=None):
    if horizon not in HORIZONS: raise ValueError("Unsupported horizon")
    frame=validate_ohlcv(bars)
    if as_of not in frame.index: raise ValueError("Chronos cutoff missing from cache")
    backend=backend if backend is not None else LocalChronos()
    return FittedChronos(frame,horizon,backend,
                         {"fit_cutoff":pd.Timestamp(as_of).isoformat(),"zero_shot":True,
                          "checkpoint":MODEL_ID,"revision":REVISION,"revision_date":"2024-11-28",
                          "pretraining_cutoff":"Unknown; model revision existence verified, not proof of dataset exclusion",
                          "load_seconds":getattr(backend,"load_seconds",None),"context_limit":CONTEXT,
                          "interval_level":.8,"paid_inference":False})
