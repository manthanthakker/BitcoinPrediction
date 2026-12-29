"""Nested research runner and matched, dependence-aware scoring."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..technical import make_research_dataset,ResearchDataset,TECHNICAL_FEATURES
from ..experiment import _clip_dataset,_normalize
from ..benchmark import score_predictions
from ..research_paper import simulate_horizon
from ..models.chronos2_ablation import B,C
from .protocol import DAY,MODELS,nested_folds,regimes,day,validate_protocol

def feature_columns(group):
    returns=tuple(x for x in TECHNICAL_FEATURES if x.startswith("log_return_"))
    return {"A":returns,"B":returns+B,"C":returns+C}[group]

def forecast_fold(bars,fold,model,group,h,seed,p,checkpoint,private_root):
    """Train entirely on bars/labels through cutoff; only causal history reaches inference."""
    origins=fold.origins()
    history=bars.loc[:fold.end]
    if fold.cutoff>=fold.start or fold.cutoff not in history.index or origins[-1]>history.index[-1]:
        raise ValueError("Invalid forecast fold")
    train=history.loc[:fold.cutoff]
    if len(train)<p["minimum_train_days"]:
        raise ValueError("Insufficient preregistered train history")
    # Construct features twice: fit sees no evaluation or future label rows.
    ds=make_research_dataset(history,h)
    fit_ds=_clip_dataset(make_research_dataset(train,h),fold.cutoff)
    x=ds.features.loc[origins]; close=ds.close.loc[origins]
    if model=="persistence":
        raw=pd.DataFrame({"forecast":close.to_numpy(),"model_version":"persistence-v1"})
    elif model=="xgboost":
        from ..models.xgboost import fit_xgboost
        cols=list(feature_columns(group))
        sub=ResearchDataset(fit_ds.features.loc[:,cols],fit_ds.labels,fit_ds.close)
        fitted=fit_xgboost(sub,fold.cutoff,h,seed=seed)
        raw=fitted.predict(x,close)
    elif model in ("chronos2","chronos2_lora"):
        from ..models.chronos2 import LocalChronos2,fit_chronos2,horizon_returns
        from ..models.chronos2_lora import fit_chronos2_lora
        covs={"A":(),"B":B,"C":C}[group]
        cov=ds.features.loc[:,list(covs)] if covs else None
        # Align all groups to the same point-in-time feature warmup.
        first=ds.features.index[0]-h*DAY
        aligned=train.loc[first:]
        train_cov=cov.loc[:fold.cutoff] if cov is not None else None
        backend=LocalChronos2(checkpoint=checkpoint)
        if model=="chronos2":
            fitted=fit_chronos2(aligned,fold.cutoff,h,backend)
        else:
            fitted=fit_chronos2_lora(aligned,fold.cutoff,h,private_root,steps=p["lora_steps"],
                validation_days=p["lora_validation_days"],seed=seed,backend=backend,covariates=train_cov,
                batch_size=4*(1+len(covs)))
        fitted.returns=horizon_returns(history.loc[first:],h)
        fitted.covariates=cov
        raw=fitted.predict(x,close)
    else: raise ValueError("Unknown model")
    rows=_normalize(raw,model,model,h,origins,close)
    rows["seed"]=seed;rows["group"]=group;rows["fit_cutoff"]=fold.cutoff
    return rows

def attach_actual(rows,bars):
    r=rows.copy()
    for c in ("origin","target_date","fit_cutoff"): r[c]=pd.to_datetime(r[c],utc=True,format="mixed")
    if r.duplicated(["model","horizon","seed","origin"]).any() or not ((r.target_date-r.origin).dt.days==r.horizon).all():
        raise ValueError("Duplicate or misaligned forecasts")
    if not (r.fit_cutoff<r.origin).all(): raise ValueError("Fit cutoff must strictly precede origin")
    if not r.target_date.isin(bars.index).all(): raise ValueError("Unsettled targets")
    prices=bars.Close
    if not np.allclose(r.origin_close,prices.loc[r.origin],rtol=1e-10,atol=1e-8): raise ValueError("Origin price mismatch")
    r["actual"]=prices.loc[r.target_date].to_numpy()
    r["actual_log_return"]=np.log(r.actual/r.origin_close)
    r["forecast_log_return"]=np.log(r.forecast/r.origin_close)
    if not np.isfinite(r[["actual_log_return","forecast_log_return"]]).all().all(): raise ValueError("Nonfinite forecasts")
    regime=regimes(bars).loc[r.origin]
    r["trend"]=regime.trend.to_numpy();r["volatility_regime"]=regime.volatility.to_numpy()
    r["absolute_return_error"]=(r.forecast_log_return-r.actual_log_return).abs()
    return r

def _seeds(model,p):
    return p["seeds"] if model in ("xgboost","chronos2_lora") else [p["seeds"][0]]

def _batch(bars,fold,m,g,h,p,checkpoint,root,runner):
    return pd.concat([runner(bars,fold,m,g,h,s,p,checkpoint,root) for s in _seeds(m,p)],ignore_index=True)

def retrospective(bars,p,checkpoint,root,runner=forecast_fold):
    validate_protocol(p)
    all_rows=[]; selections=[]; sensitivity=[]
    for h in p["horizons"]:
        for outer,inner in nested_folds(p,h):
            if outer.end+h*DAY not in bars.index: raise ValueError("Missing retrospective target")
            for m in MODELS:
                # Equal origin and seed weighting; hyperparameters selected only on nested inner folds.
                candidates=[]
                for g in p["candidates"][m]:
                    if len(p["candidates"][m])==1:
                        candidates.append((0.,g))
                        continue
                    validation=[]
                    for f in inner:
                        if f.end+h*DAY>outer.cutoff: raise ValueError("Inner label crosses outer cutoff")
                        result=attach_actual(_batch(bars,f,m,g,h,p,checkpoint,root,runner),bars)
                        validation.append(result)
                    v=pd.concat(validation,ignore_index=True)
                    score=float(v.absolute_return_error.mean())
                    candidates.append((score,g))
                    for seed,sub in v.groupby("seed"):
                        sensitivity.append({"model":m,"horizon":h,"outer_start":outer.start.isoformat(),
                            "group":g,"seed":int(seed),"validation_return_mae":float(sub.absolute_return_error.mean()),"count":len(sub)})
                _,chosen=min(candidates,key=lambda item:(item[0],item[1]))
                selections.append({"model":m,"horizon":h,"outer_start":outer.start.isoformat(),
                    "outer_end":outer.end.isoformat(),"cutoff":outer.cutoff.isoformat(),
                    "last_inner_target":(inner[-1].end+h*DAY).isoformat(),"selected":chosen,
                    "candidate_scores":{g:score if len(candidates)>1 else None for score,g in candidates}})
                result=attach_actual(_batch(bars,outer,m,chosen,h,p,checkpoint,root,runner),bars)
                all_rows.append(result.assign(outer_start=outer.start))
    return pd.concat(all_rows,ignore_index=True),selections,sensitivity

def score(rows,bars,p,*,confirmatory=False):
    """Score per seed, not pseudoreplicated observations; compare mean seed losses per origin."""
    if set(rows.model)!=set(MODELS) or set(rows.horizon)!=set(p["horizons"]): raise ValueError("Missing preregistered models/horizons")
    metrics=[];paper=[];regime=[];failure=[];comparison=[];equity=[]
    for h,subset in rows.groupby("horizon"):
        expected=pd.DatetimeIndex(sorted(subset.origin.unique()))
        if not expected.equals(pd.date_range(expected[0],expected[-1],freq="D")): raise ValueError("Noncontiguous origin cohort")
        # For confirmation, require the complete prespecified horizon cohort.
        if confirmatory:
            start=day(p["prospective_origin_start"])
            if not expected.equals(pd.date_range(start,periods=p["prospective_origins"],freq="D")):
                raise ValueError("Incomplete prospective cohort; no confirmatory inference")
        for m,g in subset.groupby("model"):
            if set(g.seed)!=set(_seeds(m,p)): raise ValueError("Wrong seed set")
            for seed,s in g.groupby("seed"):
                s=s.sort_values("origin")
                if not pd.DatetimeIndex(s.origin).equals(expected): raise ValueError("Unmatched dates/seeds")
                label=f"{m}-s{seed}"
                r=s.assign(model=label)
                met=score_predictions(r)
                met.update(seed=int(seed),family=m,return_mae_bps=10000*met["log_return_mae"],
                           nonzero_prediction_fraction=float((s.forecast_log_return!=0).mean()),
                           actual_up_fraction=float((s.actual_log_return>0).mean()))
                if s.interval_level.notna().all() and s.interval_level.nunique()==1:
                    met["mean_interval_width_log_return"]=float(np.log(s.upper/s.lower).mean())
                metrics.append(met)
                # A live receipt is issued after the next day opened: daily bars cannot establish an executable fill.
                if not confirmatory:
                    curve,sim=simulate_horizon(bars,r,s.target_date.min()-(h-1)*DAY,int(h),p["fee_bps"],p["slippage_bps"])
                    paper.append({**sim,"family":m,"seed":int(seed)});equity.append(curve.assign(model=label,horizon=h))
                for field in ("trend","volatility_regime"):
                    for category,t in s.groupby(field):
                        regime.append({"model":label,"family":m,"horizon":int(h),"seed":int(seed),
                            "regime_type":field,"regime":category,"count":len(t),
                            "return_mae_bps":float(t.absolute_return_error.mean()*10000),
                            "directional_accuracy":float((np.sign(t.forecast_log_return)==np.sign(t.actual_log_return)).mean())})
                failure += [{"model":label,"horizon":int(h),"origin":x.origin.isoformat(),
                    "regime":x.trend,"group":x.group,"absolute_return_error_bps":float(x.absolute_return_error*10000)}
                    for x in s.nlargest(5,"absolute_return_error").itertuples()]
        family_loss=subset.groupby(["model","origin"]).absolute_return_error.mean().unstack("model").loc[expected]
        base=family_loss.persistence.to_numpy()
        n=len(base);block=p["block_days"]
        if n<2*block: continue
        rng=np.random.default_rng(42)
        # Same resamples across all families within a horizon. Bonferroni simultaneous CIs across all tested families/horizons.
        idx=(rng.integers(n,size=(p["bootstrap_repeats"],int(np.ceil(n/block)),1))+np.arange(block))%n
        idx=idx.reshape(p["bootstrap_repeats"],-1)[:,:n]
        alpha=p["alpha"]/((len(MODELS)-1)*len(p["horizons"]))
        for m in MODELS[1:]:
            delta=family_loss[m].to_numpy()-base
            # Primary effect = mean paired log-return absolute loss difference.
            draws=delta[idx].mean(axis=1)
            lo,hi=np.quantile(draws,[alpha/2,1-alpha/2])
            effect=delta.mean()/base.mean() if base.mean()>0 else None
            comparison.append({"model":m,"reference":"persistence","horizon":int(h),"count":n,
                "delta_return_mae_bps":float(delta.mean()*10000),"relative_delta":None if effect is None else float(effect),
                "simultaneous_ci_low_bps":float(lo*10000),"simultaneous_ci_high_bps":float(hi*10000),
                "familywise_alpha":p["alpha"],"block_days":block,"replicates":p["bootstrap_repeats"],
                "confirmatory":confirmatory,"credible_improvement":bool(confirmatory and effect is not None and effect<=-p["minimum_effect"] and hi<0)})
    return {"metrics":metrics,"paper":paper,"equity":pd.concat(equity,ignore_index=True) if equity else pd.DataFrame(),"regimes":regime,
            "failures":failure,"paired":comparison}
