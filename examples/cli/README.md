# Finthesis offline CLI

The CLI is a thin adapter over the same Python SDK and local artifact store.
It never loads network credentials or interprets dynamic plugin entry points.
Run commands explicitly; validation and planning do not fetch datasets or fit
models.

From a checkout (Python 3.10+, no third-party dependencies for the fixture):

```sh
export PYTHONPATH=src
WORKSPACE=./local-research
mkdir -p "$WORKSPACE"
python -m finthesis.experiences.cli --workspace "$WORKSPACE" prepare-demo > "$WORKSPACE/demo.json"
python -m finthesis.experiences.cli --workspace "$WORKSPACE" validate "$WORKSPACE/demo.json"
python -m finthesis.experiences.cli --workspace "$WORKSPACE" plan "$WORKSPACE/demo.json"
python -m finthesis.experiences.cli --workspace "$WORKSPACE" run "$WORKSPACE/demo.json"
```

The demo explicitly binds the deterministic offline synthetic dataset and
prepares a zero-return Persistence inference run. No training, real funds
or paid API. Repeating the same run on the same implementation/workspace
reuses its verified run identity and artifact digests.

## Other commands

`catalog [--family model]`, `describe <id> [--family FAMILY] [--version VERSION]`,
`status <run_id>`, `cancel <run_id> [--attempt N]`,
`list <run_id> [--attempt N]`, `inspect <artifact-ref.json>`,
`put-artifact <kind> <payload.json>`, `compare <selection.json>`,
`report <selection.json> [--asset SYMBOL]`.

Prefix each with `python -m finthesis.experiences.cli --workspace WORKSPACE`.
`list` returns the verified terminal manifest including its input/output artifact
references; `inspect` takes one exact reference in a JSON/YAML file. No arbitrary
model checkpoint, shell execution, network provider or live trading route
is exposed. `put-artifact` only imports typed store payloads from an explicit
local file; it does not grant trust in a dataset's underlying provenance.

A bare versioned ResearchSpec JSON/YAML file is accepted for validate/plan.
To execute, supply a version-1 configuration with exact content references
from the same workspace:

```json
{
  "schema_version": 1,
  "spec": {"...": "the complete versioned ResearchSpec"},
  "bindings": {"dataset:root.bind-data": {"kind": "dataset_binding", "digest": "64-character hash", "size_bytes": 123, "schema_version": 1}},
  "backtest_policies": {},
  "evaluation_policy": null
}
```

A backtest policy uses the canonical `BacktestPolicy` JSON shape returned
through the SDK: replay sessions/date range, accounting, annualization and
explicit open/close/action artifact references. A forecast evaluation uses
a frozen `EvaluationPolicy` JSON shape. Every required immutable input digest
must be present; CLI does not acquire missing inputs. To bind real,
authorized local snapshots use the SDK's explicit binding operations.

A selection file contains `{"baseline":{"run_id":"...","scope":"root"},
"candidates":[{"run_id":"...","scope":"root"}]}`; use explicit `arm-000`
etc. for grouped runs. `report` returns SVG as a JSON string field.
The CLI never searches among outcomes.

JSON is supported without extras. YAML is separately optional (tested with
PyYAML 6.0.3); install only if needed. Both formats reject duplicate keys,
nonfinite numbers and oversized/deep data. YAML aliases, anchors, unsafe
tags and non-JSON values are rejected.

## Output and exits

Each completed operation emits one JSON document on stdout, including failed
or cancelled run records. Errors print a structured error on stderr. No
human log text is mixed into JSON output. Exits: 0 success, 2 malformed
arguments/configuration, 3 rejected validation/planning/binding,
4 missing identifiers/evidence, 5 failed/cancelled or rejected execution,
6 other local runtime errors, 130 interrupted. `status` itself succeeds if
a saved record is returned, regardless of that record's own outcome.

A package-source digest supplies the CLI implementation identity; optional
dependencies must still follow the pinned environment for reproducibility.
CLI source digest binds source, not an OS-level sandbox or machine identity.
