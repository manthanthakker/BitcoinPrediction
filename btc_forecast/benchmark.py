"""Frozen latest-12-month, shared-target benchmark for historical research."""
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
import pandas as pd
from .technical import make_research_dataset,HORIZONS
from .data import validate_ohlcv
from .research_paper import simulate_horizon

MODELS=("persistence","moving_average","random_forest","lstm","arima","xgboost","lightgbm","garch","chronos")

def _fit(name,bars,ds,cutoff,horizon,chronos_backend=None):
    if name in MODELS[:5]:
        from .benchmark_reference import fit_reference
        return fit_reference(name,bars,ds,cutoff,horizon)
    if name=="chronos":
        from .chronos_model import fit_chronos
        return fit_chronos(bars,cutoff,horizon,chronos_backend)
    from .research import fit_model
    return fit_model(name,ds,cutoff,horizon,bars)

def classification_metrics(p,y):
    p=np.asarray(p,dtype=float);y=np.asarray(y,dtype=float)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all(): raise ValueError("Invalid probability")
    bins=np.minimum((p*10).astype(int),9)
    calibration=[];ece=0.
    for i in range(10):
        rows=bins==i
        if rows.any():
            predicted=float(p[rows].mean());actual=float(y[rows].mean());n=int(rows.sum())
            ece+=n/len(p)*abs(predicted-actual)
            calibration.append({"bin":i,"count":n,"predicted":predicted,"actual":actual})
    safe=np.clip(p,1e-8,1-1e-8)
    return {"brier":float(np.mean((p-y)**2)),"log_loss":float(-np.mean(y*np.log(safe)+(1-y)*np.log(1-safe))),
            "classification_accuracy":float(np.mean((p>=.5)==(y>0))),
            "ece_10_bins":float(ece),"calibration_bins":calibration}

def score_predictions(rows):
    error=rows.forecast-rows.actual
    result={"model":str(rows.model.iloc[0]),"horizon":int(rows.horizon.iloc[0]),"count":len(rows),
            "mae_usd":float(error.abs().mean()),"rmse_usd":float(np.sqrt(error.pow(2).mean())),
            "log_return_mae":float((rows.forecast_log_return-rows.actual_log_return).abs().mean()),
            "directional_accuracy":float((np.sign(rows.forecast_log_return)==np.sign(rows.actual_log_return)).mean()),
            "nominal_interval_level":None,"interval_coverage":None,"mean_interval_width_usd":None,
            "brier":None,"log_loss":None,"classification_accuracy":None,"ece_10_bins":None,
            "calibration_bins":[],"volatility_mae":None,"volatility_rmse":None}
    if rows[["lower","upper","interval_level"]].notna().all().all():
        result.update(nominal_interval_level=float(rows.interval_level.iloc[0]),
                      interval_coverage=float(rows.actual.between(rows.lower,rows.upper).mean()),
                      mean_interval_width_usd=float((rows.upper-rows.lower).mean()))
    if rows.probability_up.notna().all():
        result.update(classification_metrics(rows.probability_up,rows.actual_log_return>0))
    if "predicted_volatility" in rows and rows.predicted_volatility.notna().all():
        from .garch_model import risk_metrics
        result.update(risk_metrics(rows))
    return result

def run_benchmark(bars,models,horizons=(1,7),holdout_months=12,fee_bps=10.,slippage_bps=5.,chronos_backend=None):
    bars=validate_ohlcv(bars)
    models=list(models);horizons=list(horizons)
    if len(set(models))!=len(models) or not models or any(m not in MODELS for m in models):
        raise ValueError("Choose unique known benchmark models")
    if len(set(horizons))!=len(horizons) or not horizons or any(h not in HORIZONS for h in horizons) or holdout_months<1:
        raise ValueError("Invalid benchmark horizons or holdout length")
    end=bars.index[-1]
    start=end+pd.Timedelta(days=1)-pd.DateOffset(months=holdout_months)
    dates=pd.date_range(start,end,freq="D",tz="UTC")
    if "chronos" in models and chronos_backend is None:
        from .chronos_model import LocalChronos
        chronos_backend=LocalChronos()
    predictions=[];scores=[];paper=[];curves=[];training=[]
    for horizon in horizons:
        ds=make_research_dataset(bars,horizon)
        cutoff=start-pd.Timedelta(days=horizon)
        origins=dates-pd.Timedelta(days=horizon)
        if not origins.isin(ds.labels.index).all():
            raise ValueError("Incomplete holdout or feature warmup; use longer contiguous history")
        x=ds.features.loc[origins]
        y=ds.labels.loc[origins]
        for name in models:
            tick=perf_counter()
            fitted=_fit(name,bars,ds,cutoff,horizon,chronos_backend)
            fit_seconds=perf_counter()-tick
            tick=perf_counter()
            result=fitted.predict(x,ds.close.loc[origins]).reset_index(drop=True)
            predict_seconds=perf_counter()-tick
            if (not pd.DatetimeIndex(result.origin).equals(origins) or not pd.DatetimeIndex(result.target_date).equals(dates)):
                raise ValueError(f"Misaligned holdout predictions from {name}")
            result["actual"]=y.target_close.to_numpy()
            result["actual_log_return"]=y.target_log_return.to_numpy()
            result["realized_volatility"]=y.realized_volatility.to_numpy()
            score=score_predictions(result)
            score.update({"fit_seconds":fit_seconds,"predict_seconds":predict_seconds,
                          "inference_seconds_per_origin":predict_seconds/len(result)})
            curve,sim=simulate_horizon(bars,result,start,horizon,fee_bps,slippage_bps)
            curve["model"]=name;curve["horizon"]=horizon
            predictions.append(result);scores.append(score);paper.append(sim);curves.append(curve)
            training.append({"model":name,"horizon":horizon,**fitted.metadata})
    report={"holdout_target_start":start.isoformat(),"holdout_target_end":end.isoformat(),
            "holdout_days":len(dates),"data_start":bars.index[0].isoformat(),"data_end":end.isoformat(),
            "data_bars":len(bars),"model_names":models,"horizons":horizons,
            "metrics":scores,"paper":paper,"training":training,
            "notice":"Frozen historical model evaluation, not investment advice or a performance guarantee. BTC regimes change."}
    return pd.concat(predictions,ignore_index=True),pd.concat(curves,ignore_index=True),report

def save_benchmark(bars,cache,out,models,horizons,source,holdout_months,fee_bps,slippage_bps):
    from .research import save_json
    predictions,curves,report=run_benchmark(bars,models,horizons,holdout_months,fee_bps,slippage_bps)
    report["source"]=source
    report["source_sha256"]=hashlib.sha256(Path(cache).read_bytes()).hexdigest()
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    predictions.to_csv(output/"research_benchmark_predictions.csv",index=False)
    curves.to_csv(output/"research_benchmark_equity.csv",index=False)
    pd.DataFrame([{k:v for k,v in s.items() if k!="calibration_bins"} for s in report["metrics"]]).to_csv(output/"research_benchmark_metrics.csv",index=False)
    pd.DataFrame(report["paper"]).to_csv(output/"research_benchmark_paper.csv",index=False)
    save_json(output/"research_benchmark.json",report)
    return report
