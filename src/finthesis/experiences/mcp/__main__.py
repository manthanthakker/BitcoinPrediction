"""Launch discovery-only MCP or explicitly operator-approved offline configs.

Optional runtime: install official `mcp==1.30.0` in a separate compatible
environment. No model weights, hosted LLM or API key needed. Default server
offers discovery and read-only validation, and cannot execute a plan.

Example local agent stdio configuration (operator-owned, not passed as tools)::

    {"mcpServers": {"finthesis": {
      "command": "/path/to/local/python",
      "args": ["-m", "finthesis.experiences.mcp", "--root",
               "/path/to/private/workspace", "--synthetic-demo", "--enable-submit"]
    }}}

Synthetic demo uses the exact CLI prepare-demo config and SDK binding, not
historical market results. Alternatively run CLI `prepare-demo` or create a
versioned run configuration with explicit immutable artifacts, then start with
`--approved-config /operator/reviewed/config.json --enable-submit`. Tool callers
cannot select this path. Only the local operator may add `--enable-cancel` or
`--allow-row-results` after authorizing disclosure to the connected agent.
For multiple approved configs, construct ResearchTools with a trusted SDK and
ApprovedPlan objects, then call serve(). This interface is not an OS sandbox;
do not register untrusted plugins or expose private market data without rights.
"""
import argparse

from ...sdk import ResearchClient
from ..cli.config import RunConfig
from ..common import implementation_sha256 as code_identity,offline_demo_config
from .service import ApprovedPlan,ResearchTools,SAFE_ARTIFACTS,EXPLICIT_RESULT_ARTIFACTS
from .server import serve


def synthetic_demo(client):
    """The exact same frozen synthetic fixture config as the CLI prepare-demo."""
    config=RunConfig.from_document(offline_demo_config(client))
    plan=client.plan(config.spec,backtest_policies=config.backtest_policies)
    return ApprovedPlan("Synthetic BTC-like fixture; not historical market data",
                        plan,config.bindings,frozenset({"predictions"}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,help="Trusted operator-owned local workspace")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--synthetic-demo",action="store_true",help="Approve only the tiny synthetic fixture")
    group.add_argument("--approved-config",help="Operator-specified versioned CLI config with frozen local artifacts")
    parser.add_argument("--enable-submit",action="store_true",help="Allow preapproved offline plans")
    parser.add_argument("--max-seconds",type=int,default=120,
                        help="Operator-selected execution ceiling, 1–300 seconds")
    parser.add_argument("--enable-cancel",action="store_true",help="Allow cancellation of preapproved runs")
    parser.add_argument("--allow-row-results",action="store_true",help="Operator explicitly permits forecast/ledger/label output")
    args=parser.parse_args()
    config=RunConfig.read(args.approved_config) if args.approved_config else None
    client=ResearchClient.local(args.root,code_sha256=code_identity(),
                                evaluation_policy=config.evaluation_policy if config else None)
    approved=()
    if args.synthetic_demo:
        approved=(synthetic_demo(client),)
    elif config:
        plan=client.plan(config.spec,backtest_policies=config.backtest_policies)
        kinds=EXPLICIT_RESULT_ARTIFACTS if args.allow_row_results else SAFE_ARTIFACTS
        approved=(ApprovedPlan("Operator-approved local configuration",plan,config.bindings,kinds),)
    serve(ResearchTools(client,approved,allow_submit=args.enable_submit,allow_cancel=args.enable_cancel,max_seconds=args.max_seconds))


if __name__=="__main__":
    main()
