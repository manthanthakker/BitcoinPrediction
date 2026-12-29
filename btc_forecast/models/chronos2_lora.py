"""Explicit private CPU LoRA fine-tuning of the pinned Chronos-2 model."""
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import json
import random
import numpy as np
import pandas as pd
from .chronos2 import LocalChronos2,FittedChronos2,horizon_returns,CONTEXT,REVISION,VERSION
from ..chronos_windows import build_windows
from ..data import validate_ohlcv
from ..registry import BuiltinAdapter

RANK=4
ALPHA=8
SEED=42
TARGET_MODULES=["self_attention.q","self_attention.v"]
STEPS=64
BATCH=4
LEARNING_RATE=1e-5


def fit_chronos2_lora(bars,cutoff,horizon,output_root,*,steps=STEPS,batch_size=BATCH,
                      learning_rate=LEARNING_RATE,validation_days=180,backend=None,
                      covariates=None,checkpoint=None,seed=SEED):
    """Train using only closed target windows, and save checkpoint privately.

    Exactly fixed-horizon validation windows are used for checkpoint selection.
    Test labels never enter training inputs. No full-training fallback permitted.
    """
    if not isinstance(seed,int) or not 0<=seed<2**32 or not isinstance(steps,int) or not 1<=steps<=10000 or not isinstance(batch_size,int) or not 1<=batch_size<=64 or not np.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("Invalid LoRA hyperparameters")
    try:
        import torch,peft
        from transformers import TrainerCallback
    except ImportError as exc:
        raise RuntimeError("Install pinned PEFT; refusing full fine-tuning fallback") from exc
    from importlib.metadata import version
    if version("chronos-forecasting")!=VERSION or version("peft")!="0.18.1":
        raise RuntimeError("Use the pinned Chronos-2 LoRA environment")
    frame=validate_ohlcv(bars)
    windows=build_windows(frame,cutoff,horizon,validation_days=validation_days,covariates=covariates)
    base=backend if backend is not None else LocalChronos2(checkpoint=checkpoint)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.use_deterministic_algorithms(True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=Path(output_root)/f"chronos2-lora-h{horizon}-{pd.Timestamp(cutoff).date()}-{stamp}"
    out.mkdir(parents=True,exist_ok=False)
    logs=[];counts={}
    class LogCallback(TrainerCallback):
        def on_train_begin(self,args,state,control,model=None,**kwargs):
            if model is None or not hasattr(model,"get_nb_trainable_parameters"):
                raise RuntimeError("Expected PEFT LoRA model, refusing full training")
            trainable,total=model.get_nb_trainable_parameters()
            if not 0<trainable<total: raise RuntimeError("LoRA did not reduce trainable parameters")
            counts.update(trainable=int(trainable),total=int(total))
        def on_log(self,args,state,control,logs=None,**kwargs):
            record={"step":int(state.global_step)}
            for k,v in (logs or {}).items():
                if isinstance(v,(int,float)) and np.isfinite(v):record[k]=float(v)
            if len(record)>1:
                log_record=json.dumps(record,allow_nan=False)
                with (out/"training.jsonl").open("a") as stream: stream.write(log_record+"\n")
                self_logs.append(record)
    self_logs=logs
    tick=perf_counter()
    cadence=max(1,steps//2)
    tuned=base.pipeline.fit(inputs=list(windows.train),prediction_length=horizon,
        validation_inputs=list(windows.validation),finetune_mode="lora",
        lora_config={"r":RANK,"lora_alpha":ALPHA,"target_modules":TARGET_MODULES,"lora_dropout":0.0},
        context_length=CONTEXT,min_past=CONTEXT,learning_rate=learning_rate,num_steps=steps,
        batch_size=batch_size,output_dir=out,callbacks=[LogCallback()],remove_printer_callback=True,
        seed=seed,data_seed=seed,full_determinism=True,optim="adamw_torch",
        logging_steps=1,eval_steps=cadence,save_steps=cadence,disable_tqdm=True,
        report_to="none")
    elapsed=perf_counter()-tick
    if not counts or not any("loss" in r for r in logs):
        raise RuntimeError("Missing verified LoRA training metrics")
    if not any("eval_loss" in r for r in logs):
        raise RuntimeError("Missing chronological validation metrics")
    meta={**windows.metadata,"checkpoint_revision":REVISION,"finetune_mode":"lora","rank":RANK,
          "alpha":ALPHA,"target_modules":TARGET_MODULES,"steps":steps,"batch_size":batch_size,
          "learning_rate":learning_rate,"seed":seed,"trainable_parameters":counts["trainable"],
          "total_parameters":counts["total"],"trainable_fraction":counts["trainable"]/counts["total"],
          "training_seconds":elapsed,"training_log":logs,"private_checkpoint_dir":str(out)}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    fitted=FittedChronos2(horizon_returns(frame,horizon),horizon,LocalChronos2(pipeline=tuned),meta,
                        name="chronos2_lora_multivariate" if covariates is not None else "chronos2_lora",
                        version=f"chronos2-synth-{REVISION[:12]}-lora-r{RANK}-s{steps}",covariates=covariates)
    return fitted


class Chronos2LoRAAdapter(BuiltinAdapter):
    def fit_batch(self,context,options):
        if "output_root" not in options: raise ValueError("Supply a private ignored output_root for LoRA training")
        return fit_chronos2_lora(context.bars,context.cutoff,context.horizon,**options)

class Chronos2Adapter(BuiltinAdapter):
    def fit_batch(self,context,options):
        from .chronos2 import fit_chronos2
        if set(options)-{"checkpoint"}: raise ValueError("Unsupported Chronos-2 options")
        return fit_chronos2(context.bars,context.cutoff,context.horizon,LocalChronos2(**options))

class Chronos2MultivariateAdapter(BuiltinAdapter):
    def fit_batch(self,context,options):
        opts=options.copy()
        columns=opts.pop("covariate_columns",None)
        if not columns or len(set(columns))!=len(columns) or any("__" not in name for name in columns):
            raise ValueError("Specify unique namespaced point-in-time feature columns")
        if "output_root" not in opts or "covariates" in opts:
            raise ValueError("Supply private output_root; covariates come exclusively from the feature store")
        frame=context.dataset.features.loc[:,columns]
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite as-of features")
        return fit_chronos2_lora(context.bars,context.cutoff,context.horizon,covariates=frame,**opts)
