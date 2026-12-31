"""Self-contained local HTML; no external assets, requests or forms."""
from base64 import b64encode
from html import escape
from math import isfinite


def _e(value):
    return escape(str(value),quote=True) if value is not None else "—"


def _number(value):
    if type(value) in (int,float):
        return f"{value:,.6g}" if isfinite(value) else "—"
    return _e(value)


def _table(headers,rows,*,identifier=None):
    attr=f' id="{_e(identifier)}"' if identifier else ""
    return (f'<div class="table-wrap"><table{attr}><thead><tr>'+''.join(f'<th>{_e(x)}</th>' for x in headers)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{_e(x)}</td>' for x in row)+'</tr>' for row in rows)
            +'</tbody></table></div>')


def _chart(points,keys,title):
    """Draw only observed finite values; break lines at missing points."""
    width,height=680,210
    left,right,top,bottom=56,660,22,176
    values=[point.get(key) for point in points for key in keys if type(point.get(key)) in (int,float) and isfinite(point[key])]
    if not values:return "<p>No saved numeric evidence.</p>"
    scale=max(abs(value) for value in values) or 1.
    low,high=min(values)/scale,max(values)/scale
    if low==high:
        low-=.5
        high+=.5
    lines=[f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_e(title)}" class="plot">',
           f'<path d="M {left} {top} V {bottom} H {right}" stroke="#8396ad" fill="none"/>',
           f'<text x="4" y="{top+4}" font-size="11">{_e(_number(high*scale))}</text>',
           f'<text x="4" y="{bottom+4}" font-size="11">{_e(_number(low*scale))}</text>']
    colors=("#146fba","#dc7d18","#0c8b78")
    for index,key in enumerate(keys):
        color=colors[index%len(colors)]; chunk=[]
        def flush():
            if len(chunk)==1:
                x,y=chunk[0];lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')
            elif chunk:
                coords=" ".join(f"{x:.2f},{y:.2f}" for x,y in chunk)
                lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            chunk.clear()
        for i,point in enumerate(points):
            value=point.get(key)
            if type(value) not in (int,float) or not isfinite(value):
                flush();continue
            x=left+(right-left)*i/max(1,len(points)-1)
            y=bottom-(bottom-top)*(value/scale-low)/(high-low)
            chunk.append((x,y))
        flush()
        lines.append(f'<text x="{left+index*160}" y="207" font-size="12" fill="{color}">{_e(key)}</text>')
    first=points[0].get("at",points[0].get("origin",""))[:10]
    last=points[-1].get("at",points[-1].get("origin",""))[:10]
    lines.extend((f'<text x="{left}" y="194" font-size="11">{_e(first)}</text>',
                  f'<text x="{right}" y="194" text-anchor="end" font-size="11">{_e(last)}</text>',"</svg>"))
    return "".join(lines)


def render_html(snapshot):
    catalog=snapshot["catalog"];runs=snapshot["runs"];selected=snapshot["selected"]
    style="""body{font:15px system-ui,sans-serif;margin:0;background:#f3f6fa;color:#172c43}
    header{background:#12263d;color:white;padding:28px max(24px,calc((100vw - 1180px)/2));}
    h1{margin:0;font-size:30px} h2{font-size:21px;margin-top:0} h3{font-size:16px}
    main{max-width:1180px;margin:auto;padding:24px} section,.card{background:white;border:1px solid #dbe4ee;border-radius:12px;padding:20px;margin-bottom:18px}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}.card{margin:0}
    .small,small{color:#53697f}.big{font-size:25px;font-weight:650}nav{display:flex;flex-wrap:wrap;gap:14px;margin:18px 0}
    a{color:#146fba}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;text-align:left;font-size:13px}
    th{background:#edf3fa;color:#32485f}td,th{padding:9px;border-bottom:1px solid #e2e9f1;vertical-align:top;overflow-wrap:anywhere}
    .plot{max-width:100%;background:#fff;border:1px solid #e0e6ed;border-radius:6px;margin-bottom:12px}
    .warning{background:#fef3d8;border-radius:7px;padding:9px}.mono{font-family:ui-monospace,monospace;overflow-wrap:anywhere}
    input{padding:8px;border:1px solid #b9c8d8;border-radius:6px;width:min(100%,320px);margin-bottom:8px}
    summary{cursor:pointer;font-weight:650} .comparison-image{width:100%;height:auto}
    """
    buf=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; script-src \'unsafe-inline\'; img-src data:">',
         '<title>Finthesis local diagnostics</title><style>',style,'</style></head><body><header><h1>Finthesis diagnostics</h1>',
         '<p>One research engine, shared evidence. Read-only local snapshot.</p></header><main>',
         '<p class="warning">Local research only. This dashboard does not start jobs, fetch market data, send data to an agent, or place trades. Metrics are saved evidence, not recommendations.</p>',
         '<nav><a href="#catalog">Components</a><a href="#runs">Runs</a><a href="#evidence">Evidence</a><a href="#interfaces">Interfaces &amp; trace</a></nav>',
         '<div class="grid">']
    counts=snapshot["catalog_status_counts"]
    for title,value in (("Components",len(catalog)),("Fixture checks passed",counts.get("passed",0)),
                        ("Untested",counts.get("untested",0)),("Local runs",snapshot["run_count"])):
        buf.append(f'<div class="card"><small>{_e(title)}</small><div class="big">{_e(value)}</div></div>')
    buf.extend(('</div><section id="catalog"><h2>Component catalog</h2><p class="small">Exact-version declarations and supplied conformance evidence; untested is not failure or certification.</p>',
                '<label for="catalog-filter">Filter components</label><br><input id="catalog-filter" placeholder="Model, evaluator, version…" autocomplete="off">',
                _table(("ID","Family","Version","Capabilities","Conformance"),
                       ((x["id"],x["family"],x["version"],", ".join(x["capabilities"]),x["conformance"]) for x in catalog),identifier="catalog-table"),
                '</section><section id="runs"><h2>Runtime lifecycle</h2>'))
    if snapshot["run_index_truncated"]:buf.append('<p class="warning">Run index truncated to bounded first 100 identities. Use --run to inspect another exact run ID.</p>')
    if not runs:buf.append('<p>No run records found.</p>')
    else:
        buf.append(_table(("Run ID","Attempt","Status","Evidence","Time (s)","Cost (¢)","Failure"),
                         ((r["run_id"],r.get("attempt"),r["status"],r["evidence_status"],_number(r.get("elapsed_seconds")),
                           r.get("charged_cents"),r.get("failure_code")) for r in runs)))
    selected_id=snapshot["selected_run_id"]
    row=next((r for r in runs if r["run_id"]==selected_id),None)
    if row and row.get("stages"):
        buf.extend(('<h3>Selected stage trace</h3>',_table(("Stage","Status","Time (s)","Failure"),
                     ((s["id"],s["status"],_number(s["elapsed_seconds"]),s["failure"]) for s in row["stages"]))))
    buf.extend(('</section><section id="evidence"><h2>Selected evidence</h2>',f'<p class="mono">{_e(selected_id)}</p>',
                f'<p>{_e(selected["status"])} · {_e(selected.get("workflow"))} · {_e(selected.get("calendar"))} · cutoff {_e(selected.get("as_of"))}</p>'))
    if not snapshot["row_disclosure"]:
        buf.append('<p class="warning">Row-level values and plots are hidden. Explicit local --allow-row-results requires appropriate data rights.</p>')
    for metric in selected.get("metrics",[]):
        buf.extend((f'<h3>{_e(metric["stage"])} — {_e(metric["evidence_kind"])} metrics</h3>',
                    f'<p class="small">Cohort: {_e(metric["cohort_status"])} · policy SHA {_e(metric["policy_sha256"])}</p>',
                    _table(("Metric","Value","Unit","Direction","Samples"),((m["name"],_number(m["value"]) if m["defined"] else "undefined",
                           m["unit"],m["direction"],m["sample_count"]) for m in metric["values"]))))
    for series in selected.get("series",[]):
        if series["kind"]=="equity":
            buf.append(f'<h3>{_e(series["stage"])} · Equity, exposure, drawdown, costs</h3>')
            if "points" in series:
                for keys,title in ((["equity"],"Net equity"),(["exposure","drawdown"],"Exposure and drawdown"),
                                   (["costs"],"Per-period simulated costs")):
                    buf.append(f'<p>{_e(title)}</p>'+_chart(series["points"],keys,title))
        else:
            buf.append(f'<h3>{_e(series["stage"])} · {_e(series["model_id"])} @ {_e(series["model_version"])}</h3>')
            if not series["has_matched_labels"]:buf.append('<p class="small">No matched settled labels in this evidence. Actuals are not fabricated.</p>')
            if "points" in series:
                assets=sorted({p["asset"] for p in series["points"]})
                for asset in assets:
                    points=[p for p in series["points"] if p["asset"]==asset]
                    buf.append(f'<p>{_e(asset)} · predicted vs settled actual</p>'+_chart(points,["prediction","actual"],"Forecast vs actual"))
        if series.get("truncated"):
            buf.append(f'<p class="small">First {_e(len(series["points"]))} of {_e(series["total"])} points shown, no imputation.</p>')
    comparison=selected.get("comparison")
    if comparison:
        buf.append(f'<h3>Baseline comparison · {_e(comparison["status"])}</h3>')
        if comparison.get("deltas"):
            buf.append(_table(("Arm","Metric","Delta","Improvement","Unit","Uncertainty"),
                              ((d["arm"],d["metric"],_number(d["delta"]),_number(d["improvement"]),d["unit"],
                                "not estimated") for d in comparison["deltas"])))
        if comparison.get("svg"):
            src=b64encode(comparison["svg"].encode()).decode("ascii")
            buf.append(f'<img class="comparison-image" alt="Saved comparison plot" src="data:image/svg+xml;base64,{src}">')
    hypothesis=selected.get("hypothesis")
    if hypothesis:
        buf.append(f'<h3>Hypothesis · {_e(hypothesis["status"])}</h3>')
        if hypothesis.get("outcome"):
            buf.append(f'<p>Outcome: {_e(hypothesis["outcome"])}</p>')
            buf.append(_table(("Role","Status","Matched","Improvement","Interval low","Interval high"),
                              ((a["role"],a["status"],a["matched_count"],_number(a["improvement"]),
                                _number(a["interval_low"]),_number(a["interval_high"])) for a in hypothesis["arms"])))
    if selected.get("artifacts"):
        buf.extend(('<details><summary>Artifact references</summary>',_table(("Stage","Kind","SHA-256","Bytes"),
                     ((a["stage"],a["kind"],a["digest"],a["size_bytes"]) for a in selected["artifacts"])),'</details>'))
    interfaces=snapshot["interfaces"]
    trace=interfaces["trace"]
    buf.extend(('</section><section id="interfaces"><h2>SDK, CLI and MCP status</h2>',
               _table(("Surface","Status"),(("Python SDK",interfaces["sdk"]),("CLI",interfaces["cli"]),
                   ("Optional MCP SDK version",interfaces["mcp_optional_version"] or "not installed"),
                   ("MCP server",interfaces["mcp_server_status"]),("Tool trace",trace["status"]))),
                '<p class="small">All interfaces share local runtime IDs. Tool traces are operator-supplied diagnostics, not authoritative metric evidence. Raw prompts, credentials and exception text are excluded.</p>'))
    if trace["entries"]:
        buf.append(_table(("Sequence","Tool","OK","Run","Request SHA","Response SHA"),
                          ((r["sequence"],r["tool"],r["ok"],r.get("run_id"),r["request_sha256"],r["result_sha256"]) for r in trace["entries"])))
    buf.extend(('</section></main><script>const q=document.querySelector("#catalog-filter");q.addEventListener("input",()=>{const v=q.value.toLowerCase();document.querySelectorAll("#catalog-table tbody tr").forEach(row=>{row.hidden=!row.textContent.toLowerCase().includes(v);});});</script></body></html>'))
    return "".join(buf)
