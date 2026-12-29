"""Read-only experiment explorer for validated standard artifacts; no remote JS or training."""
from html import escape
from pathlib import Path
import json
import numpy as np
from fastapi import HTTPException
from fastapi.responses import HTMLResponse
from .experiment import list_runs,read_run


def _records(frame):
    return json.loads(frame.to_json(orient="records",date_format="iso"))


def _option(value,label,selected):
    return f'<option value="{escape(str(value),quote=True)}"'+(" selected" if value==selected else "")+f'>{escape(str(label))}</option>'


def _format(value):
    if value is None or (isinstance(value,float) and not np.isfinite(value)):
        return "Unavailable"
    if isinstance(value,(float,np.floating)): return f"{value:,.4f}"
    return str(value)


def _table(rows,columns):
    headers="".join(f"<th>{escape(str(name))}</th>" for name in columns)
    cells="".join("<tr>"+"".join(f"<td>{escape(_format(row.get(name)))}</td>" for name in columns)+"</tr>" for row in rows)
    return f"<section class='scroll'><table><thead><tr>{headers}</tr></thead><tbody>{cells}</tbody></table></section>"


def _chart(rows):
    if rows.empty: return "<p>No matching forecast rows.</p>"
    frame=rows.sort_values("target_date")
    actual=frame.actual.to_numpy(dtype=float);forecast=frame.forecast.to_numpy(dtype=float)
    if not np.isfinite(np.r_[actual,forecast]).all(): raise ValueError("Invalid chart values")
    interval=frame[["lower","upper"]].notna().all().all()
    series=[actual,forecast]
    if interval: series.extend([frame.lower.to_numpy(),frame.upper.to_numpy()])
    bottom=min(x.min() for x in series);top=max(x.max() for x in series)
    if bottom==top: bottom-=1;top+=1
    xs=np.linspace(80,800,len(frame))
    def points(values):
        ys=20+240*(top-values)/(top-bottom)
        return " ".join(f"{x:.2f},{y:.2f}" for x,y in zip(xs,ys))
    band=""
    if interval:
        band=f'<polygon fill="#a7f3d0" opacity=".45" points="{points(series[2])} {" ".join(reversed(points(series[3]).split()))}"/>'
    first=escape(str(frame.target_date.iloc[0])[:10]);last=escape(str(frame.target_date.iloc[-1])[:10])
    return f"""<figure><svg viewBox="0 0 830 305" role="img" aria-label="Actual vs predicted Bitcoin price in USD">
<text x="3" y="28" font-size="13">{top:,.0f}</text><text x="3" y="260" font-size="13">{bottom:,.0f}</text>
<line x1="80" y1="20" x2="80" y2="260" stroke="#94a3b8"/><line x1="80" y1="260" x2="800" y2="260" stroke="#94a3b8"/>
{band}<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{points(actual)}"/>
<polyline fill="none" stroke="#ea580c" stroke-width="2.4" stroke-dasharray="7 3" points="{points(forecast)}"/>
<text x="80" y="286" font-size="13">{first}</text><text x="800" y="286" font-size="13" text-anchor="end">{last}</text>
</svg><figcaption>USD · <span class="blue">Actual</span> · <span class="orange">Predicted</span> {("· shaded reported model interval" if interval else "· no interval reported")}</figcaption></figure>"""



def _training_chart(records,model,horizon):
    entries=[r for r in records if r.get("model")==model and r.get("horizon")==horizon and
             r.get("metadata",{}).get("training_log") and not r.get("prospective")]
    if not entries: return "<p>No iterative training curve recorded for this model.</p>"
    entry=entries[-1]
    meta=entry["metadata"];logs=meta["training_log"]
    series={}
    for key in ("loss","eval_loss"):
        values=[(float(r["step"]),float(r[key])) for r in logs if key in r and "step" in r and np.isfinite(r[key])]
        if values: series[key]=np.asarray(values)
    if not series:return "<p>No finite training/validation loss recorded.</p>"
    xs=np.concatenate([v[:,0] for v in series.values()]);ys=np.concatenate([v[:,1] for v in series.values()])
    xmin,xmax=xs.min(),xs.max();ymin,ymax=ys.min(),ys.max()
    if xmax==xmin:xmax+=1
    if ymax==ymin:ymax+=1
    colors={"loss":"#2563eb","eval_loss":"#ea580c"}
    curves=[]
    for key,arr in series.items():
        x=70+730*(arr[:,0]-xmin)/(xmax-xmin);y=20+240*(ymax-arr[:,1])/(ymax-ymin)
        points=" ".join(f"{a:.2f},{b:.2f}" for a,b in zip(x,y))
        curves.append(f'<polyline fill="none" stroke="{colors[key]}" stroke-width="2.4" points="{points}"/>')
        curves.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2" fill="{colors[key]}"/>' for a,b in zip(x,y))
    return f"""<figure><svg viewBox="0 0 830 305" role="img" aria-label="Training and validation loss">
<text x="3" y="28">{ymax:.3g}</text><text x="3" y="260">{ymin:.3g}</text>
<line x1="70" y1="20" x2="70" y2="260" stroke="#94a3b8"/><line x1="70" y1="260" x2="800" y2="260" stroke="#94a3b8"/>
{''.join(curves)}<text x="70" y="286">{xmin:g}</text><text x="800" y="286" text-anchor="end">{xmax:g}</text>
</svg><figcaption>Step · normalized training objective (not USD error) · blue training loss · orange chronological validation loss</figcaption></figure>
<p>Checkpoint cutoff {escape(str(entry.get('cutoff')))} · rank {escape(str(meta.get('rank')))} · trainable {escape(str(meta.get('trainable_parameters')))} / {escape(str(meta.get('total_parameters')))} parameters.</p>"""

def attach_experiment_routes(app,root):
    root=Path(root)
    def runs():
        try: return list_runs(root)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            raise HTTPException(503,"Experiment artifact invalid or incomplete") from exc
    def selected(run_id):
        ids={r["run_id"] for r in runs()}
        if run_id not in ids: raise HTTPException(404,"Unknown experiment run")
        try: return read_run(root/run_id)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            raise HTTPException(503,"Experiment artifact invalid") from exc

    @app.get("/experiments/runs")
    def experiment_runs():
        return {"runs":runs()}

    @app.get("/experiments/runs/{run_id}")
    def experiment_summary(run_id:str):
        manifest,tables=selected(run_id)
        return {"manifest":manifest,"metrics":tables["metrics"],"paper":tables["paper"],
                "prospective":_records(tables["prospective"])}

    @app.get("/experiments/runs/{run_id}/predictions")
    def experiment_predictions(run_id:str,model:str|None=None,horizon:int|None=None):
        _,tables=selected(run_id);frame=tables["predictions"]
        if model is not None: frame=frame[frame.model==model]
        if horizon is not None: frame=frame[frame.horizon==horizon]
        return {"predictions":_records(frame)}

    @app.get("/experiments",response_class=HTMLResponse)
    def experiment_dashboard(dataset:str|None=None,run_id:str|None=None,model:str|None=None,
                             horizon:int|None=None,metric:str|None=None):
        manifests=runs()
        head="""<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC experiment explorer</title><style>
body{font:15px system-ui;background:#f8fafc;color:#0f172a;max-width:1150px;margin:auto;padding:1.5rem}
h1{font-size:2rem}a{color:#2563eb}form{display:flex;flex-wrap:wrap;gap:1rem;align-items:end;background:white;padding:1rem;border-radius:10px}
label{display:flex;flex-direction:column;gap:.4rem}select,button{padding:.65rem;border:1px solid #cbd5e1;border-radius:6px}
button{background:#2563eb;color:white}table{border-collapse:collapse;width:100%;background:white}td,th{padding:.6rem;text-align:left;border-bottom:1px solid #e2e8f0}
.scroll{overflow:auto}figure{background:white;padding:1rem;border-radius:10px;margin:1rem 0}.blue{color:#2563eb}.orange{color:#ea580c}svg{width:100%}.note{color:#475569}
</style></head><body><a href="/research">Legacy research dashboard</a><h1>BTC experiment explorer</h1>
<p class="note">Historical research and prospective estimates only. No investment advice, guaranteed accuracy, or trading.</p>"""
        if not manifests: return head+"<p>No completed experiment runs. Use the experiment CLI to create an offline run.</p></body></html>"
        datasets=sorted({m["data_name"] for m in manifests})
        dataset=dataset or datasets[0]
        subset=[m for m in manifests if m["data_name"]==dataset]
        if not subset: raise HTTPException(404,"Unknown dataset")
        run_id=run_id if run_id in {m["run_id"] for m in subset} else subset[0]["run_id"]
        manifest,tables=selected(run_id)
        frame=tables["predictions"]
        models=sorted(frame.model.unique());horizons=sorted(map(int,frame.horizon.unique()))
        model=model if model in models else models[0];horizon=horizon if horizon in horizons else horizons[0]
        relevant=[m for m in tables["metrics"] if m["horizon"]==horizon]
        fields=sorted({key for row in relevant for key,value in row.items()
                       if isinstance(value,(int,float)) and not isinstance(value,bool) and key not in {"horizon","count"}})
        metric=metric if metric in fields else "mae_usd" if "mae_usd" in fields else (fields[0] if fields else None)
        select=lambda label,name,opts:f'<label>{escape(label)}<select name="{name}">{opts}</select></label>'
        form="<form method='get'>"+select("Dataset","dataset","".join(_option(d,d,dataset) for d in datasets))
        form+=select("Experiment","run_id","".join(_option(m["run_id"],m["experiment_id"]+" · "+m["run_id"],run_id) for m in subset))
        form+=select("Model","model","".join(_option(m,m,model) for m in models))
        form+=select("Horizon","horizon","".join(_option(h,f"{h} days",horizon) for h in horizons))
        form+=select("Metric","metric","".join(_option(f,f,metric) for f in fields))+"<button>Apply</button></form>"
        comparison=[r for r in relevant if metric is not None and isinstance(r.get(metric),(int,float))]
        descending=metric in {"directional_accuracy","classification_accuracy","interval_coverage"}
        comparison=sorted(comparison,key=lambda r:r[metric],reverse=descending)
        forecast=frame[(frame.model==model)&(frame.horizon==horizon)]
        future=tables["prospective"]
        future=future[(future.model==model)&(future.horizon==horizon)] if len(future) else future
        paper=[r for r in tables["paper"] if r["horizon"]==horizon]
        body=f"<p>Target dates: {escape(manifest['holdout_target_start'][:10])} – {escape(manifest['holdout_target_end'][:10])} ({manifest['holdout_days']} days)</p>"
        body+=f"<h2>Actual vs predicted · {escape(model)} · {horizon} days</h2>"+_chart(forecast)
        body+="<h2>Model metrics</h2>"+_table(comparison,["model","feature_set","scorer",metric] if metric else ["model","scorer"])
        body+="<h2>Training curves</h2>"+_training_chart(tables.get("training",[]),model,horizon)
        paired=[p for p in tables.get("paired",[]) if p.get("horizon")==horizon]
        if paired:
            if manifest.get("study_kind"):
                body+="<h2>Paired return MAE change (basis points; simultaneous intervals)</h2>"+_table(paired,
                    ["model","reference","delta_return_mae_bps","simultaneous_ci_low_bps","simultaneous_ci_high_bps","count","credible_improvement"])
            else: body+="<h2>Paired MAE change (negative is lower error)</h2>"+_table(paired,["model","reference","delta_mae_usd","ci95_low","ci95_high","block_days"])
        if manifest.get("study_kind"):
            body+="<h2>Research protocol</h2><p>"+escape(manifest["notice"])+"</p>"
            for key,title,columns in [
                ("regimes","Market regime analysis",["model","regime_type","regime","count","return_mae_bps","directional_accuracy"]),
                ("selections","Nested candidate selection",["model","outer_start","cutoff","last_inner_target","selected","candidate_scores"]),
                ("sensitivity","Validation feature sensitivity by seed",["model","outer_start","group","seed","count","validation_return_mae"]),
                ("failures","Largest absolute return errors",["model","origin","regime","group","absolute_return_error_bps"])]:
                records=[r for r in tables.get(key,[]) if r.get("horizon")==horizon]
                if records: body+="<h2>"+title+"</h2>"+_table(records,columns)
            if manifest["study_kind"]=="prospective":
                body+="<p>No executable paper returns: receipts were generated after the next-day open; intraday execution prices were not captured.</p>"
        body+="<h2>Artifact provenance</h2>"+_table([manifest],["run_id","bars_sha256","config_sha256","code_sha256"])
        body+="<h2>Prospective forecast (no observed outcome)</h2>"+_table(_records(future),["origin","target_date","forecast","probability_up","lower","upper","interval_level","generated_at","target_status"])
        body+="<h2>Hypothetical net-cost simulation</h2>"+_table(paper,["model","feature_set","strategy_return","buy_hold_return","strategy_max_drawdown","strategy_sharpe_365"])
        return head+form+body+"</body></html>"
