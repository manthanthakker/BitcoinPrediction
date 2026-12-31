# Contributing to Finthesis

**Contribute one component; reuse the research engine.** A new model,
feature, evaluator, dataset, task or strategy should not need a new agent,
backtesting engine, CLI or dashboard. Start with one narrow component and a
reproducible, offline contract test; propose public engine changes separately.

## Start locally

Python 3.11+ and the baseline SDK are enough for the standard-library
templates and tests. From the checkout:

```sh
export PYTHONPATH=src
python -S -m unittest -v templates.finthesis_plugin.test_contract
python -S -m finthesis.experiences.cli --workspace ./local-research catalog
```

Do not publish your local workspace, raw vendor data, model weights, API keys,
private experiments or account identifiers. Optional extras are not required
to start; see the individual model/provider instructions before using them.

## Copy a working scaffold

The six tiny examples under [templates/finthesis_plugin](templates/finthesis_plugin)
are runnable examples instead of abstract stubs. Copy **one** family and its
tests into your own component module; replace the template ID and behavior.

| Family | Scaffold | Contract / evidence |
| --- | --- | --- |
| Dataset | [dataset.py](templates/finthesis_plugin/dataset.py) | `DatasetProvider.snapshot(DataRequest)`; immutable point-in-time rows, units, source/snapshot hashes and license |
| Feature | [feature.py](templates/finthesis_plugin/feature.py) | `Feature.transform(ObservationContext)`; timestamped derived rows, no label access |
| Task | [task.py](templates/finthesis_plugin/task.py) | `Task.define(TaskRequest)`, optional `LabelTask.labels`; explicit horizon/calendar, independently settled labels |
| Model | [model.py](templates/finthesis_plugin/model.py) | `Model.predict(state, InferenceContext)`; exact asset/origin/target rows, no hidden fitting |
| Strategy | [strategy.py](templates/finthesis_plugin/strategy.py) | `Strategy.signal(DecisionContext)`; target weight, never an order |
| Evaluator | [evaluator.py](templates/finthesis_plugin/evaluator.py) | `Evaluator.evaluate(EvaluationContext)`; matched settled evidence, metric units and direction |

For trainable models see the [custom model notebook](examples/notebooks/01_custom_data_model.ipynb):
`TrainableModel.fit(TrainingContext)`, separate inference, safe versioned JSON
checkpoint codec, train-only transforms and cutoff checks. The
[ablation notebook](examples/notebooks/02_preregister_feature_ablation.ipynb)
demonstrates frozen hypotheses and negative results.

### Manifest and parameter schema

Each scaffold defines a `ComponentManifest` and `ComponentDescriptor`.
Choose a stable namespaced ID (`your-namespace/your-component`), exact semantic
version, family, description, SPDX-style code license, explicit capabilities,
dependencies and resource hints. Declare named parameter types, required
parameters, defaults and numeric bounds in the descriptor; constructor
validation must agree. Declare compatibility rather than invent a shortcut:
required/provided fields, task output, target/horizon units, supported
calendar, checkpoint policy, metric name/unit/direction. Examples use:

- `point-in-time` for causal features/strategies, never a claim about source
  rights or a vendor's historical vintages.
- `point`, `probability`, `quantile` for model/task output shapes;
  `trainable` versus `inference-only`, with exact required/forbidden checkpoint.
- `sequence-context` only for reviewed sequence adapters that require causal
  history and enforce price fields and target alignment.
- `network_required=True` **only** where a provider genuinely needs it;
  declaration is not authorization to access a network or incur cost.

Catalog discovery is metadata-only. An entry-point identifier is not
permission to import or execute arbitrary code.

## Worked example: one new feature

[ScaledClose](templates/finthesis_plugin/feature.py) reads an eligible close,
emits `scaled_close` under the original observation timestamp/availability,
and never mutates the input. It has one finite positive parameter.

```python
from finthesis.core.catalog import builtin_registry
from finthesis.sdk import ComponentRef
from templates.finthesis_plugin.feature import DESCRIPTOR, ScaledClose

registry = builtin_registry()
registry.register(DESCRIPTOR)
assert registry.inspect("template/scaled-close", family="feature")["id"] == DESCRIPTOR.manifest.id
feature_ref = ComponentRef("feature", DESCRIPTOR.manifest.id,
                           DESCRIPTOR.manifest.version, {"scale": 3.0})
```

Now add that reference to `DataPlan.features`; no strategy/task/model code
needs modification. To execute locally, provide the new class through the
explicit **trusted** resolver in the existing `ForecastHandlers` (not a
dynamic import of the descriptor), use the same registry in `LocalExecutor`
and `ResearchClient`, and compile/bind/submit through the SDK:

```python
from finthesis.engine.training.handlers import ForecastHandlers, reference_component

def resolve(ref):
    if (ref.id, ref.version) == (DESCRIPTOR.manifest.id, DESCRIPTOR.manifest.version):
        return ScaledClose(**dict(ref.parameters))
    return reference_component(ref)
```

The complete executable integration is
[`test_registry_and_explicit_local_feature_in_full_runtime`](templates/finthesis_plugin/test_contract.py).
It registers precisely one feature, compiles a normal offline inference
plan with the Persistence model, executes using a frozen dataset binding,
and verifies the actual persisted feature value. It leaves core/engine
files unchanged. For a research extension, the notebook uses the same
pattern with a custom model and checkpoint codec.

Custom registration makes a component discoverable to that registry; the
default CLI/MCP runtime does **not** execute a new unreviewed descriptor
merely because it appears in a catalog. Reviewed built-in integration or
explicit trusted local resolver/handler binding is required. The supplied
scaffolds also test their individual contracts; they are not all automatically
supported by every default workflow. A new task or evaluator may need a
reviewed compatible scoring adapter.

## Test requirements for each component

- Use a deterministic synthetic fixture, tiny enough for offline CI, with
  explicit timestamps, asset/calendar, units and expected values.
- Golden positive example plus a negative case for missing inputs,
  duplicates, nonfinite values, wrong dimensions/units or incompatible
  configuration. Preserve the exact declared cohort.
- When temporal data matters, prove future/delayed observations cannot affect
  an earlier decision; test missing endpoints and time-zone/session edge cases.
- For trainable models, use training-only fit with a restored checkpoint;
  no future label access, holdout fitting or silent inference fallback. Record
  seed, task/horizon, model configuration and cutoff. Compare to simple
  matched baselines and retain failed/negative results.
- Avoid importing a heavy optional dependency during discovery. Run actual
  backend verification separately; clearly distinguish a mock contract test
  from actual model quality or runtime measurements.
- Execute the family test and the relevant existing Finthesis contracts.
  Include exact test command/result, limitations and an example in the PR.

## Model/data rights, security and dependencies checklist

- [ ] Identify exact code license **and** separately licensed dataset/checkpoint
      source, revision, terms, hash, and rights to cache/redistribute. Do not
      commit vendor files or weights unless rights and intended audience permit.
- [ ] State publication and training data cutoff or explicitly mark them
      unknown; avoid claims of unseen historical holdout when overlap cannot
      be ruled out. Use synthetic/publicly authorized fixtures.
- [ ] Pin supported optional dependency versions and installation instructions.
      Separate heavyweight runtime extras from base installation; disclose
      actual tested platforms, CPU/GPU/memory assumptions and unrun backends.
- [ ] No automatic credentials, downloads, network requests or paid API calls
      during discovery/import/test. Explicit authorized capture is separate
      from offline execution, and budgets are ceilings, not spend permission.
- [ ] Use immutable evidence, safe codecs (e.g. validated JSON or verified
      safetensors), no arbitrary pickle, shell execution, remote custom model
      code, secrets in logs/artifacts, or unchecked paths.
- [ ] No live orders or trade execution; strategies emit simulated targets.
      Model accuracy or a backtest is not proof of investment returns.

Keep one component/feature per PR, focused tests and clear scope. If changing
core schemas, runtime trust boundaries or compatibility, discuss the design
with maintainers first rather than hiding a framework change in a plugin PR.

## Governance and review gates

A narrow component-family PR is the default contribution route. The structural
review gate derives the route from changed paths, including removed/renamed
paths. One component family (plus tests/examples/docs) is `component`;
multiple families or a catalog change is `integration`; changes to core
contracts, runtime, interfaces, historical research code, CI, dependency manifests or other
protected/unrecognized paths are `core`. Documentation-only changes are `docs`.
A mixed change takes the strictest route. The PR template records accountable
ownership, scope, tests, provenance/rights and compatibility. Integration/core
and any breaking change require an RFC reference; breaking changes additionally
require concrete migration steps. A passing gate is not human approval: a
maintainer must review core and integration changes and breaking migrations
before merge. Maintainers provision required status checks and review policies
in repository settings separately; this repository does not pretend a template
or script can enforce external branch protection or verify a human decision.

Prefer additive, backward-compatible evolution: stable component IDs, semantic
versions, and explicit capability compatibility. Do not silently change old
experiment semantics, stored schemas, metric definitions or checkpoint codecs.
Breaking changes need a version boundary, a deprecation notice with supported
transition period, compatibility/migration tests of older specs and artifacts,
clear conversion guidance and rollback. Use the
[core RFC template](.github/ISSUE_TEMPLATE/core_rfc.md) to document why a
compatible path is insufficient and obtain maintainer review.

### Trusted vs untrusted execution

Untrusted contributions are reviewed on GitHub-hosted CI using ordinary
`pull_request` events and a read-only repository token, not privileged
`pull_request_target`, organization secrets or self-hosted runners. Reviewed
public requirements from the base commit are provisioned separately; changes
introducing dependencies require review before network-enabled provisioning.
The tested repository snapshot and build/contract tests run in disposable
non-root containers, network disabled, no credentials or Docker socket,
read-only root filesystem, bounded compute/memory/processes and temporary
writable workspace. This reduces risk; CI workflow edits themselves are a
privileged review surface, and these containers are not a general-purpose
sandbox for arbitrary plugin code or a substitute for reviewing source.
Never grant an untrusted plugin production credentials, persistent private
artifacts, network/model downloads or paid APIs. Trusted local execution
requires an explicit allowlisted binding and a reviewed plugin, not merely
catalog discovery. Data and model rights are separate from code rights.
Budgets are ceilings, not authorization to spend; research and inference
produce hypothetical signals and evidence only, never real orders.

Run the gate locally with a JSON object containing `paths` and the exact PR
`body`: `python -S scripts/review_gate.py request.json`. This is a structural
check only; tests, review and external merge controls remain independent.
