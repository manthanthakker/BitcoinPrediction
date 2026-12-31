"""Trusted operator fixture, copied separately into each clean environment."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import asyncio
import io
import json
import sys

from finthesis.quickstart import day, ref, ASSET, BUDGET, START
from finthesis.components.datasets.local import SyntheticBars
from finthesis.core.catalog import builtin_registry
from finthesis.engine.artifacts.records import canonical
from finthesis.engine.backtest.accounting import AccountingConfig, OpenQuote, CloseMark
from finthesis.engine.backtest.handlers import BacktestHandlers, reference_backtest_component
from finthesis.engine.backtest.metrics import Annualization, valuation_sessions
from finthesis.engine.backtest.replay import ReplayConfig, utc_daily_sessions
from finthesis.engine.runtime.reference import reference_handlers
from finthesis.engine.runtime.executor import LocalExecutor
from finthesis.experiences.common import implementation_sha256
from finthesis.experiences.cli.main import main as cli
from finthesis.experiences.dashboard.reader import DashboardReader
from finthesis.experiences.mcp.service import ApprovedPlan, ResearchTools
from finthesis.sdk import ResearchClient, ResearchSpec, BenchmarkPlan, BacktestPlan, DataPlan, TimeRange, BacktestPolicy, RunSelection, to_jsonable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_mean import DESCRIPTOR, WindowMean


def hashed(value):
    return sha256(canonical(value)).hexdigest()


def factory(root, **kwargs):
    registry = builtin_registry()
    registry.register(DESCRIPTOR)
    # Explicit trusted resolver; the SDK does not auto-import opaque catalog entries.
    source = Path(__file__).with_name("window_mean.py").read_bytes()
    identity = hashed({"package": implementation_sha256(), "plugin": sha256(source).hexdigest(),
                       "driver": sha256(Path(__file__).read_bytes()).hexdigest()})
    client = ResearchClient.local(root, code_sha256=identity, registry=registry)
    handlers = dict(reference_handlers(client.artifacts, identity, registry))
    def resolve(component):
        if component.id == DESCRIPTOR.manifest.id:
            return WindowMean(**dict(component.parameters))
        return reference_backtest_component(component)
    custom = BacktestHandlers(client.artifacts, resolve_component=resolve)
    handlers["replay-intents"] = custom.replay_intents
    executor = LocalExecutor(client.executor.store, registry, handlers, code_sha256=identity)
    return ResearchClient(registry, executor, client.artifacts)


def prepare(root):
    client = factory(root)
    replay = ReplayConfig((ASSET,), "utc_daily", day(0), day(3), day(10), day(10),
                          utc_daily_sessions(day(0), day(10)))
    opens, marks = [], []
    for session in valuation_sessions(replay):
        index = (session.close_at - START).days
        opens.append(OpenQuote(ASSET, session.open_at, session.open_at, 99+index))
        marks.append(CloseMark(ASSET, session.close_at, session.close_at, 100+index))
    open_ref = client.put_artifact("open_quotes", tuple(opens))
    mark_ref = client.put_artifact("close_marks", tuple(marks))
    policy = BacktestPolicy(replay, AccountingConfig(ASSET, day(10), 10000, "USD", 10, 5),
                            Annualization("utc_daily",365), open_ref.digest, mark_ref.digest)
    arms = []
    for feature in ("technical/sma", DESCRIPTOR.manifest.id):
        data = DataPlan(ref("dataset","finthesis/synthetic-bars"), TimeRange(day(0),day(10)),
                        (ASSET,), (ref("feature",feature,{"window":3}),))
        leaf = BacktestPlan(data, ref("strategy","reference/sma-long-cash",{"asset":ASSET,"window":3,"threshold":0}),
            (ref("evaluator","reference/portfolio-scores",{"period":"synthetic UTC day","currency":"USD"}),),
            10000,"USD",10,5)
        arms.append(ResearchSpec(day(10),"UTC","utc_daily",42,BUDGET,leaf))
    spec = ResearchSpec(day(10),"UTC","utc_daily",42,replace(BUDGET,max_seconds=120),
                        BenchmarkPlan(tuple(arms),arms[0].fingerprint()))
    plan = client.plan(spec,backtest_policies={"arm-000":policy,"arm-001":policy})
    bindings = {f"dataset:arm-{i:03d}.bind-data":client.bind_backtest(plan,f"arm-{i:03d}",SyntheticBars()) for i in range(2)}
    bindings.update({f"external:open_quotes:{open_ref.digest}":open_ref,
                     f"external:close_marks:{mark_ref.digest}":mark_ref})
    return client,plan,bindings


async def mcp_run(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=sys.executable,
        args=["-I", str(Path(__file__).resolve()), "server", str(root)])
    async with stdio_client(params) as (reader,writer):
        async with ClientSession(reader,writer) as session:
            await session.initialize()
            async def call(name, args):
                result = await session.call_tool(name,arguments=args)
                if result.isError:
                    raise RuntimeError(f"MCP rejected {name}")
                return result.structuredContent["value"]
            catalog = await call("catalog",{"family":"feature","limit":50})
            if DESCRIPTOR.payload() not in catalog["items"]:
                raise RuntimeError("MCP discovery failed")
            approved = await call("approved_plans",{})
            item, = approved["items"]
            submitted = await call("submit",{"plan_id":item["plan_id"]})
            if submitted["status"] != "succeeded":
                raise RuntimeError("MCP run failed")
            outputs = await call("artifacts",{"run_id":item["run_id"],"limit":50})
            return item["run_id"], sorted(row["artifact"]["digest"] for row in outputs["items"])


def summary(client, run_id):
    manifest = client.list_artifacts(run_id)
    if manifest.status != "succeeded" or not manifest.datasets or not manifest.inputs or not manifest.outputs:
        raise RuntimeError("Missing provenance or incomplete run")
    plan = json.loads(manifest.plan_json)
    metrics = []
    for item in manifest.outputs:
        record = client.get_artifact(item.artifact)
        if item.artifact.kind == "metrics":
            metrics.append({"stage":item.stage_id,"digest":item.artifact.digest,"cohort":len(record.cohort),
                            "values":{m.name:m.value for m in record.metrics}})
    if len(metrics) != 2 or any(m["cohort"] != 7 for m in metrics):
        raise RuntimeError("Expected 7 matched fixture periods")
    if metrics[0]["digest"] != metrics[1]["digest"]:
        raise RuntimeError("Candidate differs from reference metric artifact")
    comparison = client.compare(RunSelection(run_id,scope="arm-000"),(RunSelection(run_id,scope="arm-001"),))
    if len(comparison.cohort) != 7:
        raise RuntimeError("Unexpected comparison cohort")
    return {"run_id":run_id,"spec_sha256":manifest.spec_sha256,"plan_sha256":manifest.record.plan_sha256,
        "code_sha256":manifest.record.code_sha256,"inputs":to_jsonable(manifest.inputs),
        "datasets":to_jsonable(manifest.datasets),"plugins":plan["plugins"],
        "outputs":to_jsonable(manifest.outputs),"metrics":metrics,
        "comparison_sha256":hashed(to_jsonable(comparison))}


def main(mode, root):
    client,plan,bindings = prepare(root)
    if mode == "server":
        from finthesis.experiences.mcp.server import serve
        serve(ResearchTools(client,(ApprovedPlan("Synthetic reproduction fixture",plan,bindings),),allow_submit=True))
        return
    transport = "sdk"
    mcp_digests = None
    if mode == "reviewer":
        from importlib.metadata import PackageNotFoundError, version
        try:
            available = version("mcp") == "1.30.0"
        except PackageNotFoundError:
            available = False
        if available:
            run_id,mcp_digests = asyncio.run(asyncio.wait_for(mcp_run(root),timeout=45))
            transport = "mcp-stdio"
        else:
            transport = "sdk-fallback-no-pinned-mcp"
    if transport != "mcp-stdio":
        run_id = client.submit(plan,bindings).record.run_id
    result = summary(client,run_id)
    out = io.StringIO()
    if cli(["--workspace",str(root),"catalog","--family","feature"],stdout=out,client_factory=factory):
        raise RuntimeError("CLI discovery failed")
    sdk = next(row for row in client.discover("feature") if row["id"]==DESCRIPTOR.manifest.id)
    cli_row = next(row for row in json.loads(out.getvalue()) if row["id"]==DESCRIPTOR.manifest.id)
    dashboard = DashboardReader(root,registry=client.registry).snapshot(run_id=run_id)
    dashboard_row = next(row for row in dashboard["catalog"] if row["id"]==DESCRIPTOR.manifest.id)
    if sdk != cli_row or dashboard_row["version"] != sdk["version"]:
        raise RuntimeError("Discovery mismatch")
    if mcp_digests is not None and not {m["digest"] for m in result["metrics"]} <= set(mcp_digests):
        raise RuntimeError("MCP metric digest mismatch")
    print(json.dumps({"evidence":result,"transport":transport,"discovery":["sdk","cli","dashboard"]+
                     (["mcp"] if transport=="mcp-stdio" else []),"descriptor_sha256":hashed(sdk)},sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1],Path(sys.argv[2]))
