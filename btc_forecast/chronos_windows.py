"""Causal chronological windows for direct rolling h-day return learning."""
from dataclasses import dataclass
import hashlib
import numpy as np
import pandas as pd
from .data import validate_ohlcv
from .models.chronos2 import horizon_returns,CONTEXT

DAY=pd.Timedelta(days=1)

@dataclass(frozen=True)
class ChronosWindows:
    train: tuple
    validation: tuple
    train_origins: pd.DatetimeIndex
    validation_origins: pd.DatetimeIndex
    metadata: dict


def common_holdout(bars,months=12):
    b=validate_ohlcv(bars)
    if not isinstance(months,int) or months<1: raise ValueError("Invalid holdout months")
    start=b.index[-1]+DAY-pd.DateOffset(months=months)
    return pd.date_range(start,b.index[-1],freq="D",tz="UTC")


def build_windows(bars,cutoff,horizon,context_length=CONTEXT,validation_days=180,
                  covariates=None):
    """Fixed-width train/validation targets, disjoint within & across splits.

    Validation history may include past training observations. Every target
    step must be entirely inside its split; no data after cutoff is consumed.
    The overlapping daily test origins are evaluated separately and not used
    in fitting or selection. The target series is rolling h-day log returns,
    so the terminal h-step prediction directly maps to the requested price.
    """
    b=validate_ohlcv(bars)
    cutoff=pd.Timestamp(cutoff)
    if cutoff not in b.index or context_length<30 or validation_days<2*horizon:
        raise ValueError("Invalid window cutoff or lengths")
    b=b.loc[:cutoff]
    returns=horizon_returns(b,horizon)
    split=cutoff-validation_days*DAY
    if covariates is not None:
        covariates=covariates.loc[:cutoff].copy()
        if not covariates.index.is_unique or not covariates.index.is_monotonic_increasing:
            raise ValueError("Invalid covariate index")
        if not set(covariates.index).issubset(set(b.index)):
            raise ValueError("Covariates outside bar dates")
        # Only contiguous and finite histories supported; no backfill/future interpolation.
        if not np.isfinite(covariates.to_numpy(dtype=float)).all():
            raise ValueError("Invalid covariate observations")
        returns=returns.loc[returns.index.intersection(covariates.index)]
    def windows(start,end):
        arrays=[];origins=[]
        # Derive window origins from end and move backwards to ensure target blocks don't overlap.
        earliest=max(start-DAY,returns.index[0]+(context_length-1)*DAY)
        origin=end-horizon*DAY
        while origin>=earliest:
            dates=pd.date_range(origin-(context_length-1)*DAY,origin+horizon*DAY,tz="UTC")
            if dates.isin(returns.index).all():
                values=returns.loc[dates].to_numpy(dtype=np.float32)
                if covariates is None: item=values
                else:
                    past={}
                    for key in covariates.columns:
                        data=covariates.loc[dates,key].to_numpy(dtype=np.float32,copy=True)
                        # Explicitly redact covariates in the target segment, even
                        # though the official API also masks past-only covariates.
                        data[-horizon:]=np.nan
                        past[key]=data
                    item={"target":values,"past_covariates":past}
                assert dates[context_length]>=start and dates[-1]<=end
                arrays.append(item);origins.append(origin)
            origin-=horizon*DAY
        return tuple(reversed(arrays)),pd.DatetimeIndex(list(reversed(origins)))
    if returns.empty: raise ValueError("No usable return observations")
    train,train_origins=windows(returns.index[0],split)
    validation,validation_origins=windows(split+horizon*DAY,cutoff)
    if not train or not validation: raise ValueError("Insufficient complete purged train/validation windows")
    assert train_origins[-1]+horizon*DAY<validation_origins[0]+DAY-(horizon-1)*DAY
    return ChronosWindows(train,validation,train_origins,validation_origins,{
        "fit_cutoff":cutoff.isoformat(),"train_first_target":(train_origins[0]+DAY).isoformat(),
        "train_last_target":(train_origins[-1]+horizon*DAY).isoformat(),
        "validation_first_target":(validation_origins[0]+DAY).isoformat(),
        "validation_last_target":(validation_origins[-1]+horizon*DAY).isoformat(),
        "train_windows":len(train),"validation_windows":len(validation),"context_length":context_length,
        "validation_days":validation_days,"stride_days":horizon,"horizon":horizon,
        "source_prefix_sha256":hashlib.sha256(b.to_csv().encode()).hexdigest(),
        "covariates":list(covariates.columns) if covariates is not None else []})


def main():
    """Emit split metadata without exporting provider data."""
    import argparse,json
    from .data import read_cache
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",required=True)
    parser.add_argument("--holdout-months",type=int,default=12)
    parser.add_argument("--validation-days",type=int,default=180)
    parser.add_argument("--horizons",nargs="+",type=int,choices=[1,7],default=[1,7])
    args=parser.parse_args()
    bars=read_cache(args.cache);targets=common_holdout(bars,args.holdout_months)
    reports=[]
    for horizon in args.horizons:
        cutoff=targets[0]-horizon*DAY
        w=build_windows(bars,cutoff,horizon,validation_days=args.validation_days)
        reports.append({**w.metadata,"test_first_target":targets[0].isoformat(),
                        "test_last_target":targets[-1].isoformat(),"test_target_count":len(targets)})
    print(json.dumps(reports,indent=2))


if __name__=="__main__": main()
