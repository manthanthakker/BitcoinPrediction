"""Prepare the exact F03.4 synthetic QQQ demo, then invoke a separate MCP client.

Run from the checkout with the optional official MCP SDK installed:
  PYTHONPATH=src python -m examples.agent_workflow.run --output-dir /tmp/qqq-agent --accept-synthetic

By default no data or execution occurs: the explicit acceptance flag confirms
the printed fixture-only interpretation (never a real historical QQQ test).
Operator-owned model/agent credentials are unnecessary for this fixture client.
"""
import argparse
import asyncio
from datetime import timedelta
import json
from pathlib import Path
import os
import sys

from examples.qqq_sma.run import (
    generate_fixture,make_policy,make_spec,_csv,CALENDAR,SOURCE_REVISION,DELAY,
)
from finthesis.components.datasets.local import FileBars,SessionCalendar
from finthesis.engine.backtest.metrics import valuation_sessions
from finthesis.engine.backtest.handlers import resolve_replay_snapshots,persist_replay_binding
from finthesis.experiences.common import implementation_sha256
from finthesis.experiences.agent_examples.qqq import ASSUMPTIONS,run_qqq_client
from finthesis.sdk import ResearchClient,BacktestPolicy,to_jsonable


def prepare(root):
    """Operator-only source fixture and exact immutable replay bindings, no run."""
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    workspace=root/"workspace"
    client=ResearchClient.local(workspace,code_sha256=implementation_sha256())
    fixture=generate_fixture()
    policy=make_policy(fixture)
    calendar=SessionCalendar(CALENDAR,fixture.sessions[0].open_at,
                             fixture.sessions[-1].close_at+DELAY+timedelta(seconds=1),
                             tuple(s.close_at for s in fixture.sessions),DELAY)
    spec=make_spec(policy,calendar)
    bars=root/"bars.csv"
    bars.write_text(_csv(fixture.bars),encoding="utf-8")
    provider=FileBars(bars,source_revision=SOURCE_REVISION,license="MIT",
                      volume_unit="synthetic shares",price_unit="USD/share",calendar=calendar)
    complete=valuation_sessions(policy.replay)
    opens=client.put_artifact("open_quotes",tuple(q for q in fixture.opens if q.at in {s.open_at for s in complete}))
    marks=client.put_artifact("close_marks",tuple(q for q in fixture.marks if q.at in {s.close_at for s in complete}))
    bp=BacktestPolicy(policy.replay,policy.accounting,policy.annualization,opens.digest,marks.digest)
    policies={f"arm-{i:03d}":bp for i in range(3)}
    plan=client.plan(spec,backtest_policies=policies)
    snapshots=resolve_replay_snapshots(provider,bp,plan.spec.plan.experiments[0])
    bindings={f"external:open_quotes:{opens.digest}":opens,f"external:close_marks:{marks.digest}":marks}
    for scope in policies:
        bindings[f"dataset:{scope}.bind-data"]=persist_replay_binding(client.artifacts,plan,scope,snapshots)
    config=root/"operator-approved.json"
    config.write_text(json.dumps(to_jsonable({"schema_version":1,"spec":plan.spec.to_dict(),
                    "bindings":bindings,"backtest_policies":policies}),sort_keys=True,indent=2)+"\n")
    return workspace,config


def server_environment():
    """Only explicit import roots; never forward the agent's API credentials."""
    import finthesis,mcp
    paths=(Path(finthesis.__file__).resolve().parent.parent,
           Path(mcp.__file__).resolve().parent.parent)
    return {"PYTHONPATH":os.pathsep.join(str(path) for path in dict.fromkeys(paths))}


def run(output_dir,*,accepted_synthetic=False):
    if accepted_synthetic is not True:
        raise ValueError("Review synthetic-only assumptions; use --accept-synthetic if appropriate")
    from mcp import StdioServerParameters
    root=Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Output must be new or empty")
    workspace,config=prepare(root)
    params=StdioServerParameters(command=sys.executable,args=["-m","finthesis.experiences.mcp",
        "--root",str(workspace),"--approved-config",str(config),"--enable-submit","--allow-row-results",
        "--max-seconds","180"],env=server_environment())
    return asyncio.run(asyncio.wait_for(run_qqq_client(params,accepted_synthetic=True,output_dir=root/"trace"),timeout=180))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--accept-synthetic",action="store_true")
    args=parser.parse_args()
    if not args.accept_synthetic:
        print(json.dumps({"confirmation_required":True,"assumptions":ASSUMPTIONS},indent=2))
        return 2
    trace=run(args.output_dir,accepted_synthetic=True)
    print(json.dumps(trace["final"],sort_keys=True,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
