"""Two small offline examples using the same public SDK and evidence engine.

Checkout:
    PYTHONPATH=src python -m finthesis.quickstart backtest --output-dir /tmp/finthesis-backtest
    PYTHONPATH=src python -m finthesis.quickstart forecast --output-dir /tmp/finthesis-forecast

Install the package locally (base has no runtime dependencies):
    python -m pip install .
    finthesis-quickstart backtest --output-dir /tmp/finthesis-backtest

All prices, opening quotes and close marks are synthetic; results demonstrate
software behavior only, not historical performance or investment advice. No
provider keys, paid LLM, model downloads, network, GPU, or live orders.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

from .components.datasets.local import SyntheticBars
from .engine.backtest.accounting import AccountingConfig,OpenQuote,CloseMark
from .engine.backtest.metrics import Annualization,valuation_sessions
from .engine.backtest.replay import ReplayConfig,utc_daily_sessions
from .engine.training.materialize import ForecastOrigin
from .engine.training.splits import FoldWindow,SplitSchedule
from .sdk import (ResearchClient,ResearchSpec,ComponentRef,DataPlan,TaskPlan,TimeRange,Budget,BacktestPlan,
                  BacktestPolicy,TrainPlan,InferPlan,EvaluatePlan,ForecastPolicy,EvaluationPolicy,to_jsonable)

START=datetime(2024,1,2,tzinfo=timezone.utc)
ASSET="BTC-USD"
BUDGET=Budget(60,1,0,False)


def day(index):
    return START+timedelta(days=index)


def ref(kind,identity,params=None):
    return ComponentRef(kind,identity,"0.1.0",params or {})


def source_identity():
    """Hash exact installed source and Python version, no repository location."""
    root=Path(__file__).resolve().parent
    digest=sha256(sys.version.encode())
    for file in sorted(root.rglob("*.py")):
        name,body=str(file.relative_to(root)).encode(),file.read_bytes()
        digest.update(len(name).to_bytes(8,"big")+name+len(body).to_bytes(8,"big")+body)
    return digest.hexdigest()


def _prepare(output_dir):
    output_dir=Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Quickstart output directory must be new or empty")
    output_dir.mkdir(parents=True,exist_ok=True)
    return output_dir


def _require(submission):
    if submission.record.status!="succeeded" or submission.manifest is None:
        raise RuntimeError(f"Offline quickstart run did not succeed: {submission.record.status}")
    return submission


def _output(submission,kind):
    matches=[item.artifact for item in submission.manifest.outputs if item.artifact.kind==kind]
    if len(matches)!=1:
        raise RuntimeError(f"Expected one {kind} artifact")
    return matches[0]


def _finish(path,summary,started):
    # Peak RSS is cumulative for this process and is not an enforced limit.
    try:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes=int(peak if sys.platform=="darwin" else peak*1024)
    except (ImportError,AttributeError):
        peak_bytes=None
    content={"process_peak_rss_bytes_observed":peak_bytes,"dataset":"synthetic BTC-like fixture; not actual financial performance",
             "runtime_seconds_observed":monotonic()-started,
             "declared_budget":{"max_seconds_per_run":60,"max_workers":1,"max_cost_cents":0,"network":False},
             "resource_scope":"Observed process peak RSS; no OS-level memory limit or arbitrary-plugin sandbox.",
             **summary}
    (path/"summary.json").write_text(json.dumps(content,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return content


def run_backtest(output_dir):
    """An offline SMA(3) replay with independently attested synthetic quotes."""
    started=monotonic()
    path=_prepare(output_dir)
    client=ResearchClient.local(path,code_sha256=source_identity())
    provider=SyntheticBars()
    data=DataPlan(ref("dataset","finthesis/synthetic-bars"),TimeRange(day(0),day(10)),(ASSET,),
                  (ref("feature","technical/sma",{"window":3}),))
    evaluator=ref("evaluator","reference/portfolio-scores",{"period":"synthetic UTC day","currency":"USD"})
    leaf=BacktestPlan(data,ref("strategy","reference/sma-long-cash",{"asset":ASSET,"window":3,"threshold":0}),
                      (evaluator,),10000,"USD",10,5)
    spec=ResearchSpec(day(10),"UTC","utc_daily",42,BUDGET,leaf)
    replay=ReplayConfig((ASSET,),"utc_daily",day(0),day(3),day(10),day(10),utc_daily_sessions(day(0),day(10)))
    accounting=AccountingConfig(ASSET,day(10),10000,"USD",10,5)
    sessions=valuation_sessions(replay)
    # Independent fixture prices known at synthetic open; real daily bars
    # cannot be used to attest execution-time knowledge retroactively.
    opens=[]; marks=[]
    for session in sessions:
        index=(session.close_at-START).days
        opens.append(OpenQuote(ASSET,session.open_at,session.open_at,99+index))
        marks.append(CloseMark(ASSET,session.close_at,session.close_at,100+index))
    open_ref=client.put_artifact("open_quotes",tuple(opens))
    mark_ref=client.put_artifact("close_marks",tuple(marks))
    policy=BacktestPolicy(replay,accounting,Annualization("utc_daily",365),open_ref.digest,mark_ref.digest)
    plan=client.plan(spec,backtest_policies={"root":policy})
    frozen=client.bind_backtest(plan,"root",provider)
    run=_require(client.submit(plan,{"dataset:root.bind-data":frozen,
                f"external:open_quotes:{open_ref.digest}":open_ref,f"external:close_marks:{mark_ref.digest}":mark_ref}))
    metric_ref=_output(run,"metrics")
    metrics=client.get_artifact(metric_ref)
    return _finish(path,{"workflow":"backtest","run_id":run.record.run_id,"metrics_ref":to_jsonable(metric_ref),
                         "cohort_count":len(metrics.cohort),"metrics":{m.name:m.value for m in metrics.metrics}},started)


def run_forecast(output_dir):
    """Train an offline statistical baseline; restore checkpoint; evaluate."""
    started=monotonic()
    path=_prepare(output_dir)
    client=ResearchClient.local(path,code_sha256=source_identity(),evaluation_policy=EvaluationPolicy(day(20)))
    provider=SyntheticBars()
    data=DataPlan(ref("dataset","finthesis/synthetic-bars"),TimeRange(day(0),day(20)),(ASSET,),())
    task=TaskPlan(ref("task","finthesis/log-return"),1,"utc_day","close")
    model=ref("model","finthesis/historical-mean")
    cut=day(20)
    train=ResearchSpec(cut,"UTC","utc_daily",42,BUDGET,TrainPlan(data,task,model))
    schedule=SplitSchedule(FoldWindow(day(3),day(10)),FoldWindow(day(10),day(12)),
                           FoldWindow(day(12),day(14)),FoldWindow(day(14),day(19)),cut)
    tpolicy=ForecastPolicy(tuple(ForecastOrigin(day(i),day(i)) for i in range(3,19)),"utc_daily",split=schedule)
    compiled=client.plan(train)
    binding=client.bind_forecast(compiled,"root",provider,tpolicy)
    trained=_require(client.submit(compiled,{"dataset:root.bind-data":binding}))
    checkpoint=_output(trained,"checkpoint")
    labels=_output(trained,"settled_labels")
    infer=client.plan(ResearchSpec(cut,"UTC","utc_daily",42,BUDGET,InferPlan(data,task,model,"offline",checkpoint.digest)))
    ipolicy=ForecastPolicy(tuple(ForecastOrigin(day(i),day(i)) for i in (15,16,17)),"utc_daily")
    binding=client.bind_forecast(infer,"root",provider,ipolicy)
    predicted=_require(client.submit(infer,{"dataset:root.bind-data":binding,
                        f"external:checkpoint:{checkpoint.digest}":checkpoint}))
    predictions=_output(predicted,"predictions")
    evaluator=ref("evaluator","reference/return-errors")
    evaluation=client.plan(ResearchSpec(cut,"UTC","utc_daily",42,BUDGET,
                           EvaluatePlan((evaluator,),"forecast",predictions.digest,labels.digest,task)))
    scored=_require(client.submit(evaluation,{f"external:predictions:{predictions.digest}":predictions,
                                           f"external:settled_labels:{labels.digest}":labels}))
    metric_ref=_output(scored,"metrics")
    metrics=client.get_artifact(metric_ref)
    return _finish(path,{"workflow":"forecast","training_run_id":trained.record.run_id,
                         "inference_run_id":predicted.record.run_id,"evaluation_run_id":scored.record.run_id,
                         "checkpoint_ref":to_jsonable(checkpoint),"metrics_ref":to_jsonable(metric_ref),
                         "cohort_count":len(metrics.cohort),"metrics":{m.name:m.value for m in metrics.metrics}},started)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow",choices=("backtest","forecast"))
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args(argv)
    result=(run_backtest if args.workflow=="backtest" else run_forecast)(args.output_dir)
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
