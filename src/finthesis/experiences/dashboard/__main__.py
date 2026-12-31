"""Render a read-only local diagnostics snapshot to stdout.

Use:
  finthesis-dashboard --workspace DIR --format html > dashboard.html
  finthesis-dashboard --workspace DIR --run RUN_SHA --allow-row-results --format html > dashboard.html
  finthesis-dashboard --workspace DIR --catalog-checks checks.json --agent-trace agent_trace.json --format json

The optional files are operator-selected trusted local diagnostics. No browser
listener, remote resources, model imports, automatic job submission or writes
to the research workspace. HTML output is local; share only when authorized.
"""
import argparse
import json
import sys

from .reader import DashboardReader
from .render import render_html


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",required=True)
    parser.add_argument("--run")
    parser.add_argument("--format",choices=("json","html"),default="html")
    parser.add_argument("--catalog-checks")
    parser.add_argument("--agent-trace")
    parser.add_argument("--hypothesis-digest")
    parser.add_argument("--comparison",help="Operator-selected JSON file with saved baseline/candidate run IDs and scopes")
    parser.add_argument("--allow-row-results",action="store_true")
    args=parser.parse_args(argv)
    try:
        snapshot=DashboardReader(args.workspace,catalog_checks=args.catalog_checks,
                                trace_path=args.agent_trace).snapshot(run_id=args.run,
                                include_rows=args.allow_row_results,hypothesis_digest=args.hypothesis_digest,comparison_path=args.comparison)
        print(render_html(snapshot) if args.format=="html" else json.dumps(snapshot,indent=2,allow_nan=False))
    except (ValueError,OSError,TypeError,KeyError):
        print("Unable to read verified local dashboard evidence",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
