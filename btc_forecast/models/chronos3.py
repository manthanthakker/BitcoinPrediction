"""Pinned Chronos-3 Mini zero-shot, local CPU and no text inference."""
from time import perf_counter
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .chronos2 import FittedChronos2, horizon_returns, CONTEXT, QUANTILES
from ..data import validate_ohlcv
from ..registry import BuiltinAdapter

MODEL_ID="amazon/chronos-3-mini"
REVISION="beab35ff4ac40b6a0c1c814cc2911c87af64cc2f"
VERSION="3.0.0"
WEIGHTS_SHA256="dc42c2b3f18cfac3838af76fc325a54a88ddf44b170268a80f719b133504ca4c"
CONFIG_SHA256="3cef5aa4c2a8621292c12b2918b43a817a303efca30af38859726c4245a7b014"
TRAINING_CUTOFF="2025-01-15"

class LocalChronos3:
    def __init__(self,download=False,checkpoint=None,threads=4):
        try:
            import torch
            from chronos import BaseChronosPipeline
        except ImportError as exc:
            raise RuntimeError("Install optional requirements-chronos3.txt and CPU torch") from exc
        from importlib.metadata import version
        if version("chronos-forecasting") != VERSION:
            raise RuntimeError("Use the separate pinned Chronos-3 environment")
        torch.set_num_threads(threads); self.torch=torch
        if checkpoint is not None:
            if download: raise ValueError("Cannot download from private local checkpoint")
            checkpoint=Path(checkpoint)
            for filename,expected in [("config.json",CONFIG_SHA256),("model.safetensors",WEIGHTS_SHA256)]:
                with (checkpoint/filename).open("rb") as file:
                    if hashlib.file_digest(file,"sha256").hexdigest()!=expected:
                        raise ValueError("Chronos-3 local checkpoint checksum mismatch")
        start=perf_counter()
        self.pipeline=BaseChronosPipeline.from_pretrained(
            str(checkpoint) if checkpoint is not None else MODEL_ID,
            **({} if checkpoint is not None else {"revision":REVISION}),device_map="cpu",dtype=torch.float32,
            local_files_only=not download,use_safetensors=True,trust_remote_code=False,token=False)
        self.load_seconds=perf_counter()-start

    def quantiles(self,contexts,horizon):
        items=[self.torch.as_tensor(x,dtype=self.torch.float32) for x in contexts]
        with self.torch.inference_mode():
            q,_=self.pipeline.predict_quantiles(items,prediction_length=horizon,
                quantile_levels=QUANTILES,context_length=CONTEXT,batch_size=16,
                cross_learning=False,clip_nonnegative=False,snap_integers=False,nan_context_fallback=None)
        result=[]
        for tensor in q:
            arr=tensor.detach().cpu().numpy()
            if arr.shape!=(1,horizon,len(QUANTILES)): raise ValueError("Expected univariate Chronos-3 quantile target")
            result.append(arr[0])
        return np.stack(result)

def fit_chronos3(bars,as_of,horizon,backend=None):
    frame=validate_ohlcv(bars)
    if as_of not in frame.index: raise ValueError("Chronos-3 cutoff missing from cache")
    if pd.Timestamp(as_of) < pd.Timestamp(TRAINING_CUTOFF,tz="UTC"):
        raise ValueError("Chronos-3 evaluation cutoff predates declared pretraining cutoff")
    return FittedChronos2(horizon_returns(frame,horizon),horizon,backend if backend is not None else LocalChronos3(),
        {"fit_cutoff":pd.Timestamp(as_of).isoformat(),"zero_shot":True,"checkpoint":MODEL_ID,"revision":REVISION,
         "pretraining_cutoff":TRAINING_CUTOFF,"pretraining":"Real and synthetic, per official training data; historical BTC inclusion not ruled out",
         "target":"rolling h-day log return; forecast terminal h step, not sum of marginal quantiles",
         "context_limit":CONTEXT,"interval_level":.8,"paid_inference":False},
        name="chronos3",version=f"chronos3-mini-{REVISION[:12]}-{VERSION}",
        uncertainty_method="Chronos-3 Mini rolling h-day return q10/q50/q90; nominal 80%")

class Chronos3Adapter(BuiltinAdapter):
    def fit_batch(self,context,options):
        if set(options)-{"checkpoint"}: raise ValueError("Unsupported Chronos-3 options")
        return fit_chronos3(context.bars,context.cutoff,context.horizon,LocalChronos3(**options))
