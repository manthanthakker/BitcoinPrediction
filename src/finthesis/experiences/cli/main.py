"""Deterministic machine-readable CLI for the same local SDK used by Python."""
import argparse
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

from ...sdk import (
    ArtifactRef, Budget, ComponentRef, DataPlan, InferPlan, ResearchClient,
    ResearchSpec, RunSelection, SDKError, TaskPlan, TimeRange, to_jsonable,
)
from .config import RunConfig,read_document,read_payload

EXIT_OK=0
EXIT_INPUT=2
EXIT_VALIDATION=3
EXIT_MISSING=4
EXIT_RUN=5
EXIT_RUNTIME=6


class InputError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self,message):
        # Arguments can include credential-bearing strings; do not echo them.
        raise InputError("Invalid command arguments; use --help")


def implementation_sha256():
    """Hash the actual package source; do not trust a caller's claimed revision."""
    root=Path(__file__).resolve().parents[2]
    digest=sha256()
    for file in sorted(root.rglob("*.py")):
        relative=file.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(8,"big"));digest.update(relative)
        source=file.read_bytes()
        digest.update(len(source).to_bytes(8,"big"));digest.update(source)
    return digest.hexdigest()


def _json(value):
    return json.dumps(to_jsonable(value),ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False)


def _selection(value):
    if not isinstance(value,dict):
        raise ValueError("Expected explicit selection object")
    return RunSelection(**value)


def _parser():
    parser=Parser(prog="finthesis",description="Local offline financial research; no implicit downloads or trading")
    parser.add_argument("--workspace",required=True,help="Explicit local research workspace")
    sub=parser.add_subparsers(dest="command",required=True)
    catalog=sub.add_parser("catalog",help="Discover available component metadata")
    catalog.add_argument("--family")
    desc=sub.add_parser("describe",help="Inspect a component descriptor")
    desc.add_argument("component_id");desc.add_argument("--family");desc.add_argument("--version")
    for name in ("validate","plan","run"):
        item=sub.add_parser(name,help={"validate":"Validate configuration without source access",
                                      "plan":"Compile metadata-only execution graph",
                                      "run":"Explicitly execute exact frozen inputs"}[name])
        item.add_argument("config")
    for name in ("status","cancel","list"):
        item=sub.add_parser(name)
        item.add_argument("run_id")
        if name!="status":
            item.add_argument("--attempt",type=int)
    inspect=sub.add_parser("inspect",help="Read an exact typed artifact reference")
    inspect.add_argument("reference",help="JSON/YAML file with kind, digest, size_bytes, schema_version")
    ingest=sub.add_parser("put-artifact",help="Explicitly import typed local artifact data")
    ingest.add_argument("kind");ingest.add_argument("payload",help="JSON/YAML artifact payload")
    for name in ("compare","report"):
        item=sub.add_parser(name,help="Read saved comparison evidence; no execution")
        item.add_argument("selection",help="JSON/YAML object: baseline, candidates")
        if name=="report":
            item.add_argument("--asset")
    sub.add_parser("prepare-demo",help="Create an offline synthetic persistence run configuration")
    return parser


def _offline_demo(client):
    """Explicit deterministic fixture binding through SDK; no vendor data."""
    from ...components.datasets.local import SyntheticBars
    from ...sdk import ForecastPolicy
    from ...engine.training.materialize import ForecastOrigin
    start=datetime(2024,1,2,tzinfo=timezone.utc)
    end=start+timedelta(days=50)
    data=DataPlan(ComponentRef("dataset","finthesis/synthetic-bars","0.1.0"),
                  TimeRange(start,end),("BTC-USD",),())
    task=TaskPlan(ComponentRef("task","finthesis/log-return","0.1.0"),1,"utc_day","close")
    spec=ResearchSpec(end,"UTC","utc_daily",42,Budget(60,1,0,False),
                      InferPlan(data,task,ComponentRef("model","finthesis/persistence","0.1.0"),"offline"))
    plan=client.plan(spec)
    origins=tuple(ForecastOrigin(start+timedelta(days=i),start+timedelta(days=i)) for i in (35,40))
    binding=client.bind_forecast(plan,"root",SyntheticBars(),ForecastPolicy(origins,"utc_daily"))
    return {"schema_version":1,"spec":plan.spec.to_dict(),
            "bindings":{"dataset:root.bind-data":to_jsonable(binding)}}


def _error(output,code,message):
    print(_json({"error":{"code":code,"message":message}}),file=output)


def main(argv=None,*,stdout=None,stderr=None,client_factory=ResearchClient.local):
    stdout=sys.stdout if stdout is None else stdout
    stderr=sys.stderr if stderr is None else stderr
    try:
        args=_parser().parse_args(argv)
    except InputError:
        _error(stderr,"invalid_arguments","Invalid command arguments; use --help")
        return EXIT_INPUT
    try:
        config=RunConfig.read(args.config) if args.command in ("validate","plan","run") else None
        if config and config.spec.budget.allow_network:
            raise InputError("CLI is offline-only; network-enabled specifications are not authorized")
        if args.command in ("compare","report"):
            raw=read_document(args.selection)
            if set(raw)!={"baseline","candidates"} or not isinstance(raw["candidates"],list):
                raise InputError("Expected baseline and candidates")
            selections=(_selection(raw["baseline"]),tuple(_selection(row) for row in raw["candidates"]))
        if args.command=="inspect":
            ref=ArtifactRef(**read_document(args.reference))
        if args.command=="put-artifact":
            payload=read_payload(args.payload)
    except (TypeError,ValueError,KeyError,OSError,OverflowError):
        _error(stderr,"invalid_config","Invalid versioned configuration or offline policy")
        return EXIT_INPUT
    try:
        client=client_factory(args.workspace,code_sha256=implementation_sha256(),
                             evaluation_policy=config.evaluation_policy if config else None,
                             allow_network=False)
        name=args.command
        status=EXIT_OK
        if name=="catalog":
            result=client.discover(args.family)
        elif name=="describe":
            result=client.describe(args.component_id,family=args.family,version=args.version)
        elif name=="validate":
            validation=client.validate(config.spec)
            # SDK validation issue details are safe structural metadata in the
            # trusted local interface; redact free-form messages that may echo config.
            result={"valid":validation.valid,"issues":[{"code":issue.code,"path":issue.path,
                                                        "severity":issue.severity} for issue in validation.issues],
                    "requirements":validation.requirements}
            status=EXIT_OK if validation.valid else EXIT_VALIDATION
        elif name in ("plan","run"):
            plan=client.plan(config.spec,backtest_policies=config.backtest_policies)
            if name=="plan":
                result={"plan":plan.to_dict(),"plan_sha256":plan.fingerprint(),
                        "required_input_digests":plan.required_input_digests()}
            else:
                submission=client.submit(plan,config.bindings)
                result=submission
                if submission.record.status in ("failed","cancelled"):
                    status=EXIT_RUN
        elif name=="status":
            result=client.status(args.run_id)
        elif name=="cancel":
            result=client.cancel(args.run_id,attempt=args.attempt)
        elif name=="list":
            result=client.list_artifacts(args.run_id,args.attempt)
        elif name=="inspect":
            result=client.get_artifact(ref)
        elif name=="put-artifact":
            result=client.put_artifact(args.kind,payload)
        elif name=="compare":
            result=client.compare(*selections)
        elif name=="report":
            result={"svg":client.report(*selections,asset=args.asset)}
        elif name=="prepare-demo":
            result=_offline_demo(client)
        else:
            raise RuntimeError("Unknown command")
        print(_json(result),file=stdout)
        return status
    except SDKError as error:
        code=error.code
        _error(stderr,code,str(error))
        if code in ("invalid_plan","invalid_component","invalid_binding","configuration","invalid_artifact","protocol_rejected"):
            return EXIT_VALIDATION
        if code in ("unknown_component","unknown_run","missing_evidence"):
            return EXIT_MISSING
        return EXIT_RUN if code in ("execution_rejected","cancel_rejected") else EXIT_RUNTIME
    except KeyboardInterrupt:
        _error(stderr,"interrupted","Local command interrupted; inspect saved run status")
        return 130
    except Exception:
        # Do not include third-party exception payloads or tracebacks in machine
        # output: they can contain paths, credentials or data.
        _error(stderr,"runtime_error","Local request could not be completed")
        return EXIT_RUNTIME
