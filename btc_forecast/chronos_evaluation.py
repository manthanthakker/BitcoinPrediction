"""Aligned, source-verified research comparison and paired uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import read_cache
from .experiment import read_run,save_run,canonical,digest
from .benchmark import score_predictions
from .research_paper import simulate_horizon

DAY=pd.Timedelta(days=1)


def pinball(actual,forecast,q):
    residual=np.asarray(actual)-np.asarray(forecast)
    return float(np.maximum(q*residual,(q-1)*residual).mean())


def paired_mae_interval(base,variant,block=14,repeats=2000,seed=42):
    """Circular block bootstrap on paired absolute error differences."""
    base=base.sort_values("target_date");variant=variant.sort_values("target_date")
    if not base.target_date.reset_index(drop=True).equals(variant.target_date.reset_index(drop=True)):
        raise ValueError("Unmatched target dates")
    errors=np.abs(variant.forecast.to_numpy()-variant.actual.to_numpy())-np.abs(base.forecast.to_numpy()-base.actual.to_numpy())
    n=len(errors)
    if n<block or block<1 or repeats<100: raise ValueError("Insufficient paired samples")
    rng=np.random.default_rng(seed)
    idx=(rng.integers(n,size=(repeats,int(np.ceil(n/block)),1))+np.arange(block))%n
    samples=errors[idx.reshape(repeats,-1)[:,:n]].mean(axis=1)
    lo,hi=np.quantile(samples,[.025,.975])
    return {"delta_mae_usd":float(errors.mean()),"ci95_low":float(lo),"ci95_high":float(hi),"block_days":block,"replicates":repeats}


def _validated_rows(rows,bars,dates):
    rows=rows.copy()
    for f in ["origin","target_date"]:rows[f]=pd.to_datetime(rows[f],utc=True,format="mixed")
    if rows.duplicated(["model","horizon","target_date"]).any():
        raise ValueError("Duplicate model targets")
    for (name,h),group in rows.groupby(["model","horizon"]):
        g=group.sort_values("target_date")
        if not pd.DatetimeIndex(g.target_date).equals(dates):
            raise ValueError(f"Unmatched target dates for {name}/{h}")
        if not (g.target_date-g.origin).eq(int(h)*DAY).all():
            raise ValueError("Invalid target horizon")
        np.testing.assert_allclose(g.actual,bars.Close.loc[g.target_date].to_numpy(),rtol=1e-12,atol=1e-7,err_msg="Actual price mismatch")
    rows["origin_close"]=bars.Close.loc[rows.origin].to_numpy()
    rows["actual_log_return"]=np.log(rows.actual/rows.origin_close)
    rows["forecast_log_return"]=np.log(rows.forecast/rows.origin_close)
    if not np.isfinite(rows[["origin_close","actual","forecast","forecast_log_return"]].to_numpy()).all() or (rows.forecast<=0).any():
        raise ValueError("Invalid forecast values")
    for f in ["lower","upper","interval_level","probability_up"]:
        if f not in rows:rows[f]=np.nan
    return rows


def compare_run(run,cache,prior=None,prior_sha256=None,prior_models=("chronos",),fee_bps=10.,slippage_bps=5.):
    manifest,tables=read_run(run)
    bars=read_cache(cache)
    if hashlib.sha256(Path(cache).read_bytes()).hexdigest()!=manifest["data"]["sha256"]:
        raise ValueError("Price cache hash does not match source run")
    dates=pd.date_range(manifest["holdout_target_start"],manifest["holdout_target_end"],freq="D",tz="UTC")
    rows=tables["predictions"]
    prior_meta=None
    if prior is not None:
        actual_hash=digest(Path(prior).read_bytes())
        if not prior_sha256 or actual_hash!=prior_sha256:
            raise ValueError("Prior forecast artifact hash mismatch")
        p=pd.read_csv(prior);p=p[p.model.isin(prior_models)].copy()
        if set(p.model)!=set(prior_models): raise ValueError("Requested prior model absent")
        if set(p.model)&set(rows.model): raise ValueError("Duplicate prior model name")
        p["adapter"]=p.model;p["feature_set"]="prior-price-cache";p["data_name"]=manifest["data_name"]
        rows=pd.concat([rows,p],ignore_index=True)
        prior_meta={"sha256":actual_hash,"models":list(prior_models),"notice":"Previously verified historical forecast output; no rerun or retraining"}
    rows=_validated_rows(rows,bars,dates)
    metrics=[];paper=[];equity=[];paired=[]
    for (name,h),g in rows.groupby(["model","horizon"],sort=True):
        g=g.sort_values("target_date")
        m=score_predictions(g)
        m.update(scorer="forecast",feature_set=str(g.feature_set.iloc[0]))
        # q10/50/90 are explicit only for Chronos family outputs. Other empirical
        # ranges/point estimates are not silently treated as predicted quantiles.
        m["q10_q50_q90_pinball_usd"]=None
        if str(name).startswith("chronos") and g.interval_level.eq(.8).all() and g[["lower","forecast","upper"]].notna().all().all():
            m["q10_q50_q90_pinball_usd"]=float(np.mean([pinball(g.actual,g[field],q) for field,q in [("lower",.1),("forecast",.5),("upper",.9)]]))
        metrics.append(m)
        curve,p=simulate_horizon(bars,g,dates[0],int(h),fee_bps,slippage_bps)
        paper.append({**p,"feature_set":str(g.feature_set.iloc[0]),"scorer":"paper"})
        equity.append(curve.assign(model=name,horizon=h,feature_set=str(g.feature_set.iloc[0]),scorer="paper"))
        if name!="chronos2":
            reference=rows[(rows.model=="chronos2")&(rows.horizon==h)]
            if len(reference):
                paired.append({"model":name,"reference":"chronos2","horizon":int(h),
                               **paired_mae_interval(reference,g)})
    report={k:v for k,v in manifest.items() if k not in {"run_id","files"}}
    cfg={"source_run":manifest["run_id"],"prior":prior_meta,"fee_bps":fee_bps,"slippage_bps":slippage_bps}
    report.update(experiment_id=manifest["experiment_id"]+"-comparison",config_sha256=digest(canonical(cfg)),
                  comparison=cfg,notice="Historical research only; paired intervals are exploratory and not multiple-comparison adjusted.")
    return report,{"predictions":rows,"metrics":metrics,"paper":paper,"equity":pd.concat(equity,ignore_index=True),
                   "paired":paired,"training":tables["training"],"prospective":pd.DataFrame(),"config":cfg}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True);parser.add_argument("--cache",required=True)
    parser.add_argument("--out",required=True);parser.add_argument("--prior")
    parser.add_argument("--prior-sha256");parser.add_argument("--prior-models",nargs="+",default=["chronos"])
    args=parser.parse_args()
    report,tables=compare_run(args.run,args.cache,args.prior,args.prior_sha256,args.prior_models)
    output=save_run(args.out,report,tables)
    print(output)
    print(pd.DataFrame(tables["metrics"])[["model","horizon","mae_usd","rmse_usd","directional_accuracy","interval_coverage","q10_q50_q90_pinball_usd"]].to_string(index=False))


if __name__=="__main__": main()
