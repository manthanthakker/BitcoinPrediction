# Finthesis | Product & Design One-Pager + Charter
*Public project design v0.2 · implementation roadmap; capabilities not yet implemented unless explicitly marked in the tracker.*

> **Finthesis is the infrastructure layer for human and AI-driven financial research. Bring any data, any model, any evaluator and any agent.**
>
> One engine. Multiple entry points. Contribute once, use everywhere.

### Product vision
A researcher should be able to innovate on a single feature, model, strategy, dataset or evaluator without building a complete research stack. Finthesis makes that contribution discoverable, testable and reusable through a shared financial research runtime. Backtesting and evaluation are the proof layer: determine whether an idea actually improves results. No hosted LLM, brokerage or trading bot is required.

| User | Entry point | What they can do |
|---|---|---|
| Nontechnical user | Bring-your-own AI agent via MCP | Ask a question, run an experiment, get evidence |
| Developer | Python SDK / CLI | Compose and automate workflows |
| ML engineer | Plugin SDK / tests | Contribute one component; reuse the rest |
| Researcher | Notebooks / dashboard | Train, benchmark, test hypotheses, compare evidence |

### Architecture
![Finthesis agent-native architecture](agent-native-architecture.png)

**Core:** a versioned, validated research specification is the common language. The engine resolves registered components, executes the appropriate workflow, and records reproducible outputs. Core contracts and the engine are maintainer-governed; component contributors use stable SDK contracts and conformance tests. Interfaces depend on the engine, not vice versa.

### Proposed repository structure (design only)
```text
Finthesis/
├── src/finthesis/
│   ├── core/                     # Maintainers: stable contracts
│   │   ├── contracts.py          # Dataset, Feature, Model, Task, Strategy, Evaluator
│   │   ├── research_spec.py      # Typed research / experiment specification
│   │   ├── registry.py           # Discover registered components
│   │   └── schemas.py            # Validation and shared results
│   ├── components/               # Primary open contribution surface
│   │   ├── datasets/             # csv.py, market_provider.py (illustrative)
│   │   ├── features/             # sma.py, macd.py, rsi.py, volume.py
│   │   ├── tasks/                # returns.py, direction.py, volatility.py
│   │   ├── models/               # persistence.py, xgboost.py, chronos.py
│   │   ├── strategies/           # buy_hold.py, sma_crossover.py
│   │   └── evaluators/           # forecast.py, returns.py, risk.py, costs.py
│   ├── engine/                   # Maintainers: one shared runtime
│   │   ├── backtest/             # Historical replay, fills, accounting
│   │   ├── training/             # Training and fine-tuning
│   │   ├── inference/            # Historical, offline, live prediction
│   │   ├── evaluation/           # Settled labels, comparisons, statistics
│   │   ├── runtime/              # Plan, jobs, budgets and lifecycle
│   │   └── artifacts/            # Immutable results, provenance, evidence
│   ├── sdk/                      # Python facade & public plugin API
│   └── experiences/              # Thin interfaces using the same SDK
│       ├── cli/                  # Commands and machine-readable output
│       ├── mcp/                  # Bring-your-own-agent tool server
│       ├── notebooks/            # Research workflows
│       ├── dashboard/            # Catalog, backtest, model & MCP views
│       └── agent_examples/       # Optional provider-neutral examples
├── examples/                     # QQQ strategy and Chronos fine-tune
├── tests/
│   ├── contracts/                # Component conformance and time safety
│   ├── fixtures/                 # Small offline deterministic data
│   └── integration/              # End-to-end SDK, CLI, MCP parity
├── docs/                         # Charter, design, RFCs, contributor guide
├── pyproject.toml                # Minimal base; optional heavy dependencies
└── README.md
```
**How contributions flow:** add a module to the relevant component folder with its manifest, tests, license and example. The registry exposes it to the SDK, CLI and MCP after review; there is no new engine or agent code required. Keep each feature PR focused. The filenames are illustrative, not existing implementations.

### Component ecosystem and experiences
- **Datasets:** user-authorized local CSV and point-in-time snapshots, deterministic fixtures, and opt-in market-provider integrations subject to data rights.
- **Features:** SMA, MACD, RSI, volume; optional text/event features.
- **Models:** persistence, tree models, Chronos; optional LLM/diffusion/fine-tuning adapters.
- **Strategies/tasks/evaluators:** buy-and-hold, moving-average rules, return/direction/volatility tasks, forecast metrics and simulated return/risk/cost metrics.
- **Bring your own agent:** local MCP exposes discover, validate, run, status, compare, forecast and report tools. Users supply their own agent/LLM/API credentials. All experiences share the same registry, data and evidence; component, run, CLI/MCP diagnostics and research views use one backend.

### Two end-to-end examples
1. **Layperson:** “Backtest QQQ using the 150-day moving average over ten years.” Agent translates to a strategy spec, confirms entry/exit rules and costs, runs a chronological backtest, compares buy-and-hold and returns charts/metrics. No training.
2. **Researcher:** “Fine-tune Chronos using my data.” Register data and model, specify time-safe splits and baselines, train, infer, evaluate and compare evidence. A custom feature can be reused in either workflow without changing the engine.

### Components-first game plan
| Milestone (build order) | Architecture layer | Proof of completion |
|---|---|---|
| G0 | Preflight | Baseline and migration plan preserved |
| M1 | L3 — Component ecosystem | Independently extensible reference plugins |
| M2 | L1 — Core contracts | Typed spec, registry, schemas and conformance |
| M3 | L2 — Execution engine | QQQ backtest and Chronos workflow, common evidence |
| M4 | L4 — Experiences | SDK/CLI, BYO MCP, research and diagnostics views |
| G1 | Contributor/launch gate | Reproducible contribution, rights and owner review |

See [Implementation backlog & milestones](IMPLEMENTATION_BACKLOG.md) for detailed engineering tasks and live progress. It is the sole implementation tracker.

### Non-negotiables
Local-first modular monorepo, point-in-time data, no lookahead, frozen holdouts, matched comparisons, realistic execution costs, immutable provenance, explicit rights and resource budgets, no arbitrary agent shell or real-trade execution. Start with trusted components and small CPU fixtures; expand only after evidence. Preserve research confidentiality and independently governed studies. **Development uses reviewed, tested public feature PRs; unpublished research artifacts and unlicensed data remain private.**

---

## Additional vision & charter

**Audience promise:** every approved contribution is reusable through the ecosystem's other interfaces. A feature innovator need not implement an engine, agent, model or dashboard. The differentiator is the common evidence layer, not an agent wrapper or a promise of profitable forecasts.

**Scope:** strategy backtests, training/fine-tuning, historical/offline/live inference, independent evaluation, benchmark groups and preregistered hypothesis studies. Forecast returns/direction initially; add volatility, ranking and event extraction under task-specific schemas later. No trades, brokerage, mandatory hosted LLM, privileged arbitrary uploads or investment guarantees. First validate a single vertical slice for each major workflow.

### Technical charter
- **Core contracts:** typed, serializable, versioned ResearchSpec with workflow discriminator, component versions, data/as-of/calendar, dates, seeds, resource budget, validation and output policy. Backtest, train, infer, evaluate, benchmark and hypothesis-study have distinct required inputs. Spec ≠ run; hypothesis ≠ result. Canonical plan fingerprints and immutable run IDs.
- **Plugin contracts:** DatasetProvider.snapshot → immutable point-in-time snapshot; Feature.transform → indexed feature batch (optional fit on train only); Task.define → target/horizon/settlement; Model.fit/predict → checkpoint and predictions; Strategy.signal → intent/weights (not live orders); Evaluator.evaluate → task metrics on settled evidence. Each manifest has namespaced/versioned ID, capability/compatible tasks, parameter schema, inputs/outputs, dependencies, resources/network and license. Discovery reads manifests without executing unknown code. Trusted plugins explicitly enabled.
- **Runtime:** validate → resolve versions → plan → local executor → commit evidence → compare/inspect. Independent backtest, training, inference, evaluation paths; durable queued/running/succeeded/failed/cancelled states, bounded budgets, idempotency, cancellation, offline-first. Fit/tune/calibrate/test splits must use settled labels and purge overlap; inference contexts never contain future labels. No same-bar lookahead.
- **Financial data:** record observed_at, available_at, decision_at, execution_at, target_end and settled_at separately. Calendar/session semantics, currency, data rights, revision/hash, missing and adjustment policies explicit. BTC UTC days and equity sessions are not interchangeable. Historical execution defaults to next tradable open after close decision; model dividends/splits, costs, cash yield and exposure explicitly.
- **Research evidence:** artifact evolves through versioned run manifest, pinned weights/dependencies, snapshot hashes, predictions, metrics, cohort coverage, failures, resource cost and uncertainty. Matched cohorts and frozen outcome/protocol; separate exploration from confirmation and never tune on sealed future labels. Prospectively issued forecasts committed before outcomes mature; negative findings are valid.
- **Experience layer:** external agent discovers capabilities, clarifies question and assumptions, builds/validates structured spec, submits authorized run, polls status, retrieves artifacts, compares and reports. Local MCP and CLI expose same Python SDK operations: discover/describe, validate, register hypothesis, submit/status/cancel, list/read artifacts, compare, render report, forecast_live. No provider key stored in core, arbitrary shell, package install, external spend or live trade tools.
- **One evidence backend, multiple views:** catalog/conformance, data and model preview, engine/backtest diagnostics, research dashboard and MCP/CLI status use identical registry and artifact source. Read-only results, no duplicated telemetry data store. Report and traces redact credentials and restricted source data.
- **Packaging/governance:** modular monolith, CPU-only base, optional heavy model/GPU/MCP/dashboard extras. Component-only PRs include manifest, adapter, tiny fixture, tests/docs/license; maintainers review core/engine/protocol changes through RFC, schema migration and compatibility tests. Community code never executes on privileged CI. Independent reproduction required for official benchmark results; no single global score across incompatible tasks.

### Product and research acceptance
1. A nontechnical person can ask a connected compatible agent to backtest QQQ; agent returns verified metrics and assumptions with no model training.
2. A researcher can add a feature or evaluator without engine changes; it becomes discoverable in SDK, CLI and MCP, and a matched ablation compares it to a baseline.
3. An ML engineer can bring a dataset, fine-tune a pinned Chronos model and compare with persistence/tree/zero-shot on identical time-safe cohorts; tests need no paid model or GPU by default.
4. Historical, offline and live inference share timestamped prediction records; prospective scoring occurs only when labels mature.
5. The same spec through SDK, CLI and MCP yields equivalent outputs and deterministic fingerprints except volatile metadata, with failures and caveats visible.
6. Public product entry points are Finthesis SDK, CLI, MCP and research views. Independently governed research experiments remain isolated and unchanged. **Feature-level review and tests precede public merges; research publication has separate review.**

This document is the single product/design/charter source. Progress and feature acceptance are tracked only in the implementation backlog.

## Engineering scope and historical preflight

Finthesis defines its own public contracts, component catalog, runtime and user experiences. Existing research code and studies are kept separate; their command-line or API surfaces are not part of the Finthesis product contract. New contributors should develop against the Finthesis SDK and documented component interfaces rather than historical entry points.

- Keep core contracts independent of algorithms, runtime and experiences. Component manifests describe capabilities without importing optional dependencies or executing untrusted code.
- Reuse independently validated algorithms through bounded, task-compatible adapters where appropriate. A new adapter must declare its own fields, price units, calendar and version; do not silently extend UTC-day timing or historical feature semantics to equity sessions.
- Bind authorized datasets and checkpoints explicitly; enforce point-in-time availability, settled labels, matched cohorts and immutable provenance before interpreting results.
- Keep separately governed research protocols, prospective ledgers and published evidence separate from framework development. No historical research data artifacts, restricted vendor caches, checkpoints or private research data are bundled with Finthesis by default.

**Historical preflight evidence:** the F00.1 inventory and offline compatibility smoke were performed against source commit `e6557a4613627e93f6b1619dad5282c940e60554` before the general-purpose runtime was implemented. The historical 100-bar synthetic fixture and preliminary environment limitations are recorded under [F00.1 in the implementation tracker](IMPLEMENTATION_BACKLOG.md#f001--map-existing-repository). This is regression provenance, not a supported Finthesis user interface or market-performance result.
