"""Local HTML dashboard over saved research artifacts; no remote scripts."""
from html import escape
import numpy as np
import pandas as pd

def _svg(series, labels):
    data=np.concatenate([np.asarray(values,dtype=float) for _,values,_ in series])
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Invalid chart data")
    lo=float(data.min());hi=float(data.max())
    if hi==lo: hi=lo+1
    count=len(labels)
    def x(i):return 48+i*670/max(count-1,1)
    def y(v):return 220-190*(v-lo)/(hi-lo)
    lines=[]
    for name,values,color in series:
        points=" ".join(f"{x(i):.1f},{y(float(v)):.1f}" for i,v in enumerate(values))
        lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"><title>{escape(name)}</title></polyline>')
    return (f'<svg viewBox="0 0 760 256" role="img" aria-label="{escape(", ".join(n for n,_,_ in series))}">'
            f'<text x="4" y="32">{hi:,.0f}</text><text x="4" y="222">{lo:,.0f}</text>'
            +''.join(lines)+f'<text x="48" y="248">{escape(str(labels[0]))[:10]}</text>'
            f'<text x="625" y="248">{escape(str(labels[-1]))[:10]}</text></svg>')

def render_dashboard(directory,selected=None):
    predictions=pd.read_csv(directory/"predictions.csv")
    leaderboard=pd.read_csv(directory/"metrics.csv")
    required={"model","target_date","actual","forecast"}
    if predictions.empty or not required.issubset(predictions):
        raise ValueError("No valid backtest data")
    models=sorted(predictions.model.unique())
    model=selected or models[0]
    if model not in models: raise KeyError(model)
    rows=predictions[predictions.model==model].sort_values("target_date")
    actual=rows.actual.to_numpy();forecast=rows.forecast.to_numpy()
    dates=rows.target_date.tolist()
    price_chart=_svg([("Actual",actual,"#2563eb"),("Forecast",forecast,"#dc2626")],dates)
    error_chart=_svg([("Absolute error",np.abs(actual-forecast),"#7c3aed")],dates)
    from urllib.parse import quote
    links=" ".join(f'<a href="/?model={quote(name,safe="")}">{escape(name)}</a>' for name in models)
    table=leaderboard[["model","count","mae_usd","rmse_usd","directional_accuracy"]].to_html(index=False,escape=True,float_format=lambda x:f"{x:.4f}")
    latest="<p>No latest forecast artifact. Run the forecast command for intervals.</p>"
    import json
    try:
        payload=json.loads((directory/"forecast.json").read_text())
        record=next((r for r in payload["forecasts"] if r["model"]==model),None)
        if record:
            lower=record["lower_usd"];upper=record["upper_usd"]
            interval=("Insufficient residuals" if lower is None or upper is None
                      else f"${float(lower):,.2f} to ${float(upper):,.2f}")
            latest=(f'<p>Next-day close estimate: <b>${float(record["forecast_usd"]):,.2f}</b> '
                    f'for {escape(record["target_date"])}.</p><p>Empirical error band: {interval}. '
                    f'{escape(record["uncertainty_method"])}; {int(record["calibration_count"])} observations.</p>')
    except FileNotFoundError: pass
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Bitcoin research dashboard</title><style>body{{font-family:system-ui;max-width:1050px;margin:35px auto;padding:0 20px;color:#172437}}
    section{{border:1px solid #d6e0eb;border-radius:12px;padding:18px;margin:18px 0}}a{{padding:8px;display:inline-block;color:#1d4ed8}}
    svg{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:right}}
    td:first-child,th:first-child{{text-align:left}}</style></head><body><h1>Bitcoin forecasting research</h1>
    <p>Offline walk-forward results. Research only; no live trades or guaranteed returns.</p><nav>{links}</nav>
    <section><h2>{escape(model)}: Actual vs predicted (USD)</h2><p>Blue: actual · Red: forecast</p>{price_chart}</section>
    <section><h2>Absolute error history (USD)</h2>{error_chart}</section><section><h2>Latest forecast and uncertainty</h2>{latest}</section>
    <section><h2>Common-date model leaderboard</h2>{table}</section></body></html>"""
