"""Read-only API and HTML table for multi-horizon research artifacts."""
from html import escape
import json
import math
from fastapi import HTTPException
from fastapi.responses import HTMLResponse

def attach_research_routes(app,directory):
    def load(name,key):
        try:
            payload=json.loads((directory/name).read_text())
            if not isinstance(payload[key],list): raise ValueError("Invalid artifact")
            return payload
        except (OSError,ValueError,KeyError,TypeError) as error:
            raise HTTPException(503,"Research artifact unavailable; run the research CLI") from error
    @app.get("/research/forecasts")
    def research_forecasts():
        return load("research_forecasts.json","forecasts")
    @app.get("/research",response_class=HTMLResponse)
    def research_dashboard():
        rows=load("research_forecasts.json","forecasts")["forecasts"]
        def num(v):
            return "Unavailable" if v is None else f"{float(v):,.2f}"
        def prob(v):
            return "Unavailable" if v is None else f"{float(v):.1%}"
        items=[]
        for r in rows:
            items.append("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in [
                r.get("model"),r.get("horizon"),r.get("origin"),r.get("target_date"),
                num(r.get("forecast")),prob(r.get("probability_up")),prob(r.get("predicted_volatility")),
                num(r.get("lower")),num(r.get("upper")),prob(r.get("interval_level")),num(r.get("inference_seconds_per_origin")),
                r.get("uncertainty_method",""),
                ", ".join(f"{k}: {v:+.4f}" for k,v in r.get("explanation",{}).get("shap_log_return_contributions",{}).items()) or "Unavailable"])+"</tr>")
        return """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multi-horizon BTC research</title><style>body{font-family:system-ui;max-width:1250px;margin:2rem auto;padding:1rem}
table{border-collapse:collapse;width:100%}td,th{padding:.6rem;border-bottom:1px solid #ddd;text-align:left}
</style></head><body><a href="/">Original dashboard</a><h1>Multi-horizon Bitcoin research</h1>
<p>Scenario estimates, not trade signals. Probability and intervals are uncertain.</p>
<table><thead><tr><th>Model</th><th>Days</th><th>Origin UTC</th><th>Target UTC</th>
<th>Forecast USD</th><th>Up probability</th><th>Predicted horizon volatility</th><th>Lower USD</th><th>Upper USD</th><th>Nominal level</th><th>Inference s/origin</th><th>Interval method</th><th>Top SHAP log-return contributions (not causal)</th></tr>
</thead><tbody>"""+''.join(items)+"</tbody></table></body></html>"

    @app.get("/research/benchmark")
    def benchmark():
        return load("research_benchmark.json","metrics")
    @app.get("/research/benchmark/dashboard",response_class=HTMLResponse)
    def benchmark_dashboard():
        report=load("research_benchmark.json","metrics")
        def table(rows,columns):
            def fmt(value):
                if value is None: return "Unavailable"
                if isinstance(value,float): return f"{value:,.4f}"
                return str(value)
            return "<table><thead><tr>"+"".join("<th>"+escape(c)+"</th>" for c in columns)+"</tr></thead><tbody>"+"".join(
                "<tr>"+"".join("<td>"+escape(fmt(r.get(c)))+"</td>" for c in columns)+"</tr>" for r in rows)+"</tbody></table>"
        metrics=table(report["metrics"],["model","horizon","count","mae_usd","rmse_usd","directional_accuracy",
                    "brier","ece_10_bins","nominal_interval_level","interval_coverage","volatility_rmse","predict_seconds"])
        paper=table(report["paper"],["model","horizon","start","end","strategy_return","buy_hold_return",
                    "strategy_sharpe_365","strategy_max_drawdown","transactions"])
        return """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frozen holdout benchmark</title><style>body{font-family:system-ui;margin:2rem;padding:1rem}table{border-collapse:collapse;width:100%}
td,th{padding:.5rem;border-bottom:1px solid #ddd;text-align:left}section{overflow-x:auto}</style></head><body>
<a href="/research">Research forecasts</a><h1>Frozen historical holdout benchmark</h1><p>Research only. Hypothetical, not trade signals.</p><p>"""+escape(report["holdout_target_start"])+" through "+escape(report["holdout_target_end"])+"</p><h2>Same-date model assessment</h2><section>"+metrics+"</section><h2>Net-cost paper results</h2><section>"+paper+"</section></body></html>"
