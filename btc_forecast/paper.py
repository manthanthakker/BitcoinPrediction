"""Cash-only historical paper simulator. No broker or order execution."""
import numpy as np
import pandas as pd

def simulate(predictions,model,starting_cash=10000.,fee_bps=10.,slippage_bps=5.,threshold_bps=0.):
    """Forecast after origin UTC close; execute at next open, flatten at that close.
    
    Position is 0/100% long based solely on positive predicted close-to-close
    return above threshold; next open is execution price, not a signal input.
    Contiguous daily predictions required for a fair benchmark.
    """
    costs=np.array([fee_bps,slippage_bps,threshold_bps],dtype=float)
    if not np.isfinite(costs).all() or (costs<0).any() or fee_bps>=10000 or slippage_bps>=10000 or not np.isfinite(starting_cash) or starting_cash<=0:
        raise ValueError("Invalid paper simulation parameters")
    required={"model","origin","target_date","origin_close","actual_open","actual","forecast"}
    if not required.issubset(predictions):
        raise ValueError("Missing prediction fields")
    rows=predictions[predictions.model==model].copy()
    if rows.empty:
        raise ValueError("No forecasts for selected model")
    rows["target_date"]=pd.to_datetime(rows.target_date,utc=True)
    rows["origin"]=pd.to_datetime(rows.origin,utc=True)
    rows=rows.sort_values("target_date")
    if rows.target_date.duplicated().any() or not (rows.target_date-rows.origin==pd.Timedelta(days=1)).all():
        raise ValueError("Forecasts must have unique one-day target dates")
    if len(rows)>1 and not (rows.target_date.diff().dropna()==pd.Timedelta(days=1)).all():
        raise ValueError("Paper simulation requires contiguous daily forecasts")
    price_cols=["origin_close","actual_open","actual","forecast"]
    if not np.isfinite(rows[price_cols].to_numpy()).all() or (rows[price_cols]<=0).any().any():
        raise ValueError("Invalid prices")
    fee=fee_bps/10000;slip=slippage_bps/10000;threshold=threshold_bps/10000
    cash=float(starting_cash)
    first_open=float(rows.actual_open.iloc[0])
    # Buy once at first target day's open, mark-to-market until final exit.
    benchmark_qty=starting_cash/(first_open*(1+slip)*(1+fee))
    curve=[];transactions=0
    for i,row in enumerate(rows.itertuples(index=False)):
        predicted_return=row.forecast/row.origin_close-1
        long=predicted_return>threshold
        if long:
            units=cash/(row.actual_open*(1+slip)*(1+fee))
            cash=units*row.actual*(1-slip)*(1-fee)
            transactions+=2
        benchmark_equity=benchmark_qty*row.actual
        if i==len(rows)-1:
            benchmark_equity*=((1-slip)*(1-fee))
        curve.append({"target_date":row.target_date,"long":long,
                      "strategy_equity":cash,"buy_hold_equity":benchmark_equity,
                      "predicted_return":predicted_return})
    curve=pd.DataFrame(curve)
    def drawdown(values):
        equity=np.r_[starting_cash,np.asarray(values,dtype=float)]
        return float((equity/np.maximum.accumulate(equity)-1).min())
    summary={"model":model,"starting_cash":starting_cash,"fee_bps_per_side":fee_bps,
             "slippage_bps_per_side":slippage_bps,"threshold_bps":threshold_bps,
             "strategy_return":cash/starting_cash-1,
             "buy_hold_return":float(curve.buy_hold_equity.iloc[-1]/starting_cash-1),
             "strategy_max_daily_drawdown":drawdown(curve.strategy_equity),
             "buy_hold_max_daily_drawdown":drawdown(curve.buy_hold_equity),
             "paper_transactions":transactions,
             "notice":"Hypothetical historical simulation, not trading advice; daily OHLCV cannot show intraday fills, liquidity, or drawdown."}
    return curve,summary
