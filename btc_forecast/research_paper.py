"""Non-overlapping historical paper simulation with daily mark-to-market."""
import numpy as np
import pandas as pd

def _stats(values,initial):
    path=np.r_[initial,np.asarray(values,dtype=float)]
    ret=path[1:]/path[:-1]-1
    std=float(np.std(ret,ddof=1)) if len(ret)>1 else 0.
    return {"return":float(path[-1]/initial-1),
            "max_drawdown":float((path/np.maximum.accumulate(path)-1).min()),
            "sharpe_365":float(np.mean(ret)/std*np.sqrt(365)) if std>0 else None}

def simulate_horizon(bars,forecast,holdout_start,horizon,fee_bps=10.,slippage_bps=5.,cash=10000.,threshold_bps=0.):
    if not np.isfinite([fee_bps,slippage_bps,cash,threshold_bps]).all() or min(fee_bps,slippage_bps,threshold_bps)<0 or max(fee_bps,slippage_bps)>=10000 or cash<=0:
        raise ValueError("Invalid simulation settings")
    frame=forecast.sort_values("target_date").copy()
    frame["target_date"]=pd.to_datetime(frame.target_date,utc=True)
    frame["origin"]=pd.to_datetime(frame.origin,utc=True)
    if (frame.target_date-frame.origin!=pd.Timedelta(days=horizon)).any() or frame.target_date.duplicated().any():
        raise ValueError("Invalid horizon forecast timestamps")
    holdout_start=pd.Timestamp(holdout_start)
    first_target=holdout_start+pd.Timedelta(days=horizon-1)
    end=frame.target_date.max()
    schedule=pd.date_range(first_target,end,freq=f"{horizon}D",tz="UTC")
    if schedule.empty: raise ValueError("No nonoverlapping full holding intervals")
    frame=frame.set_index("target_date").loc[schedule]
    first_day=holdout_start;last_day=schedule[-1]
    fee=fee_bps/10000;slip=slippage_bps/10000;threshold=threshold_bps/10000
    initial=float(cash);cash=initial
    bench_qty=initial/(float(bars.Open.loc[first_day])*(1+slip)*(1+fee))
    rows=[];transactions=0
    for target,record in frame.iterrows():
        start=target-pd.Timedelta(days=horizon-1)
        long=float(record.forecast/record.origin_close-1)>threshold
        qty=cash/(float(bars.Open.loc[start])*(1+slip)*(1+fee)) if long else 0.
        if long: transactions+=2
        window=bars.loc[start:target]
        for day,bar in window.iterrows():
            marked=qty*float(bar.Close) if long else cash
            if long and day==target:
                cash=marked*(1-slip)*(1-fee);marked=cash
            bench=bench_qty*float(bar.Close)
            if day==last_day: bench*=((1-slip)*(1-fee))
            rows.append({"date":day,"strategy_equity":marked,"buy_hold_equity":bench,"long":long})
    curve=pd.DataFrame(rows)
    if len(curve)!=len(pd.date_range(first_day,last_day,freq="D",tz="UTC")):
        raise ValueError("Simulation dates are incomplete or overlap")
    stats=_stats(curve.strategy_equity,initial);benchmark=_stats(curve.buy_hold_equity,initial)
    summary={"model":str(forecast.model.iloc[0]),"horizon":horizon,"start":first_day.isoformat(),
             "end":last_day.isoformat(),"days":len(curve),"transactions":transactions,
             "fee_bps_per_side":fee_bps,"slippage_bps_per_side":slippage_bps,"threshold_bps":threshold_bps,
             **{"strategy_"+k:v for k,v in stats.items()},**{"buy_hold_"+k:v for k,v in benchmark.items()}}
    return curve,summary
