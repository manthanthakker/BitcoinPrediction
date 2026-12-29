"""Matched technical-feature ablation for local Chronos-2."""
from .chronos2 import fit_chronos2,LocalChronos2
from .chronos2_lora import fit_chronos2_lora
from ..registry import BuiltinAdapter
import pandas as pd
import numpy as np

B=("volume_log_change_7","volatility_7","atr_14_ratio")
C=B+("rsi_14","macd_ratio","macd_signal_ratio","ma_ratio_7","ma_ratio_30")

def ablation_inputs(context,group,external=()):
    if group not in {"A","B","C","D"}: raise ValueError("Unknown ablation group")
    if group!="D" and external: raise ValueError("External columns permitted only in group D")
    if group=="D" and (not external or len(set(external))!=len(external) or any("__" not in name for name in external)):
        raise ValueError("D requires unique namespaced external features")
    columns={"A":(),"B":B,"C":C,"D":C+tuple(external)}[group]
    features=context.dataset.features
    if not features.index.is_unique or not features.index.is_monotonic_increasing:
        raise ValueError("Invalid feature dates")
    # Every group uses the same complete feature-set start. Include h prior
    # closes so the first rolling h-return remains exactly the common start.
    start=features.index[0]
    bars=context.bars.loc[start-pd.Timedelta(days=context.horizon):]
    cov=features.loc[:,list(columns)] if columns else None
    if cov is not None and not np.isfinite(cov.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite causal feature history")
    return bars,cov

class Chronos2AblationAdapter(BuiltinAdapter):
    def fit_batch(self,context,options):
        opts=options.copy()
        group=opts.pop("group")
        mode=opts.pop("mode")
        external=opts.pop("external_columns",())
        bars,cov=ablation_inputs(context,group,external)
        checkpoint=opts.pop("checkpoint",None)
        if mode=="zero-shot":
            if opts: raise ValueError("Unsupported zero-shot ablation options")
            fitted=fit_chronos2(bars,context.cutoff,context.horizon,LocalChronos2(checkpoint=checkpoint))
            fitted.covariates=cov
        elif mode=="lora":
            if "output_root" not in opts or "batch_size" in opts or "covariates" in opts:
                raise ValueError("Supply private output_root; matched batch size is fixed by variates")
            fitted=fit_chronos2_lora(bars,context.cutoff,context.horizon,checkpoint=checkpoint,
                covariates=cov,batch_size=4*(1+(len(cov.columns) if cov is not None else 0)),**opts)
        else: raise ValueError("Unknown ablation mode")
        fitted.metadata.update(ablation_group=group,ablation_mode=mode,
            ablation_columns=list(cov.columns) if cov is not None else [],
            shared_feature_start=context.dataset.features.index[0].isoformat(),
            retrospective=True)
        return fitted
