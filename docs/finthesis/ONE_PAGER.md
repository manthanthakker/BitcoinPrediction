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
│   │   ├── datasets/             # csv.py, btc.py, yahoo.py (proposed)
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
- **Datasets:** user CSV, existing BTC data; authorized finance/market APIs (e.g., Yahoo Finance-style adapters) later.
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
Local-first modular monorepo, point-in-time data, no lookahead, frozen holdouts, matched comparisons, realistic execution costs, immutable provenance, explicit rights and resource budgets, no arbitrary agent shell or real-trade execution. Start with trusted components and small CPU fixtures; expand only after evidence. Preserve BitcoinPrediction compatibility and research confidentiality. **Development uses reviewed, tested public feature PRs; unpublished research artifacts and unlicensed data remain private.**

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
6. Existing BitcoinPrediction commands and separately governed research experiments remain unchanged. **Feature-level review and tests precede public merges; research publication has separate review.**

This document is the single product/design/charter source. Progress and feature acceptance are tracked only in the implementation backlog.

## Migration baseline (F00.1)

The maintained package at BitcoinPrediction commit `e6557a4613627e93f6b1619dad5282c940e60554` is `btc_forecast`. Preserve its import paths, CLI flags, artifact formats, and read-only API while incrementally exposing separate general-purpose Finthesis components. The original notebooks and standalone scripts are historical references; they are not the maintained baseline or evidence of model skill.

| Existing surface | Baseline implementation / reusable boundary |
|---|---|
| Data | `data.py`: explicit BTC-USD download, strict positive finite contiguous UTC-daily OHLCV validation, atomic CSV cache. `external_data.py`: declared providers and terms, verified bounded cache partitions and hashes. Wrap rather than relax the existing BTC session rule; add a separate market-calendar-aware data adapter for equity/session gaps and corporate-action policy. |
| Features and labels | `dataset.py` creates one-day supervised and latest feature rows; `technical.py` creates lagged log return, MA ratios, volatility, volume, RSI, MACD, ATR/range/body features, separate 1/7-day target/label tables. `features.py` augments research data using external blocks with availability/age checks. Reuse formulas and explicitly separate observation/availability from settled labels; do not silently change legacy feature names or warm-up semantics. |
| Model adapters | `models/`: persistence, moving average, random forest, ARIMA, LSTM, XGBoost, LightGBM, GARCH, Chronos-Bolt, Chronos-2 (+ LoRA/multivariate/ablation), Chronos-3. `models/boosted.py` and `models/reference.py` supply shared chronological fitting/calibration and frozen reference interfaces. `models.get_models` resolves original one-day model family. Reuse via bounded fit/predict contracts; preserve versions/seeds and keep expensive optional checkpoints opt-in. |
| Legacy compatibility wrappers | `baselines.py`, `lstm.py`, `boosted.py`, `xgboost_model.py`, `lightgbm_model.py`, `garch_model.py`, `chronos_model.py`, `benchmark_reference.py` re-export canonical implementations. Maintain existing modules and constructors; new components import public contracts, not UI/runtime internals. |
| Forecast evaluation and simulation | `backtest.walk_forward` and `metrics`: shared one-day test dates, expanding-window refits, USD MAE/RMSE and signed-direction accuracy. `benchmark.run_benchmark` and `score_predictions`: multi-horizon frozen holdouts, classification/calibration/volatility/quantile metrics. `paper.simulate` and `research_paper.simulate_horizon`: historical simulated fills, fee/slippage, equity/drawdown and matched benchmark. Reuse as reference tests; keep new signal/position policy distinct from execution/accounting and do not extend BTC hard-coded UTC-day timing to equity sessions. |
| Existing experiment registry/runtime | `registry.py`: DataSnapshot, FitContext, ModelAdapter, BuiltinAdapter, Registries, explicit trusted local plugin loading; data/features/models/scorers registered. `experiment.py`: config validation, version hashes, clipped custom fit/predict contexts, normalized predictions, standard immutable run artifacts, listing/read. Reuse behavior and adapt at the boundary; don't auto-load arbitrary modules or change existing config schema. |
| Additional research protocol | `study/` implements preregistered protocol/evaluation/ledger and retrospective/issue/settle entry points; `chronos_windows.py` defines purged training windows, `chronos_evaluation.py` compares matched runs. Preserve existing study/protocol and run semantics; do not mix experiment data or prospective ledgers with new implementation. |
| User experiences | `__main__.py` exposes ingest/validate/backtest/forecast/paper; `research.py` exposes multi-horizon forecast/benchmark and explicit checkpoint preparation; `external_data.py` exposes list/sync/validate; `experiment.py` exposes list-plugins/run/list-runs; optional Chronos utilities and `study.__main__` remain unchanged. `api.py`, `dashboard.py`, `research_web.py`, `experiment_web.py` serve local cached artifacts (health/forecast/forecast dashboard, research forecasts/benchmark, experiment runs/predictions); requests never train or execute real orders. Route new experiences through Finthesis only after shared engine contracts are verified. |

**Dependency pressure points.** The original CLI combines data, models, evaluation, and artifact writing. Both `dataset` and `technical` depend directly on BTC-specific `data.validate_ohlcv`; `features` depends on `technical.ResearchDataset` and external cache loading. The research runner uses algorithm-specific dispatch, while `experiment` uses the existing `registry.BuiltinAdapter` and shared feature tables. Model-specific adapters already depend on `registry` (Chronos variants) and `chronos_windows` depends on model return semantics; `registry` resolves `benchmark`/Chronos and scorer implementations lazily. Avoid creating an additional import cycle: core interfaces must have no algorithm/runtime/experience import; registry manifests expose capability metadata independently of executing arbitrary code. `api` depends on the experiment/research views; those are consumers of saved artifacts, not engine logic. Public adapters can initially wrap existing tested BTC routines, while generic calendar, new strategy signal, evaluation, immutable plan, dependency budgets, and namespace conventions are added independently.

**Migration and compatibility policy.**
1. Establish baseline fixture/CLI and API checks before moving code. Existing protocols, signatures and outputs stay intact; new contracts live in a separate namespace.
2. Build minimal component contracts and tested wrappers, then six independent plugin families. Do not move all legacy algorithms or rename public modules in one PR.
3. Give datasets exact session/cutoff semantics; no future bars, no implicit forward fill, no use of final holdout data for fitting/selection. Require stable manifests/config fingerprints and matched cohorts.
4. Expand only after tests establish parity. For QQQ and other assets, validate equity session gaps/holidays/corporate actions on deterministic fixtures before any provider-dependent example. Vendor caches, model checkpoints, paid services, proprietary information and private experiment results are not source artifacts; no real orders are in scope.

**Offline compatibility smoke (Dec 30, 2026).** At the baseline commit on Python 3.12.16, using a synthetic 100-bar fixture from `tests.fixtures.bars`, the following unchanged entry points succeeded: `python -m btc_forecast validate`; `backtest --models persistence moving_average --max-origins 10`; `forecast --models persistence moving_average`; `paper --model persistence`; `python -m btc_forecast.experiment list-plugins`; `python -m btc_forecast.external_data list`; `python -m btc_forecast.study --help`; FastAPI TestClient `GET /health` and `GET /forecast/persistence` both HTTP 200. All 100 bars ran Jan 1–Apr 10, 2022 (synthetic), with 10 matched predictions per model. Legacy persistence synthetic MAE/RMSE: 0.498403/0.510806; moving average: 1.701108/1.807140 (USD units on synthetic values). Forecast publication produced two records; paper simulation produced zero trades on persistence and 0.0 return versus 0.03573929627544192 reference return under specified synthetic fills/costs. These are compatibility checks, not actual market performance claims. Registry discovery reported 14 model IDs, 2 data, 2 feature and 2 scorer IDs; API persistence forecast returned synthetic 130.69991186010725 USD.

Reproduction: use the repository-pinned requirements with deterministic/thread settings in `.github/workflows/research-ci.yml`, generate the cache with `from tests.fixtures import bars; from btc_forecast.data import write_cache; write_cache(bars(100), "synthetic.csv")`, then run the above commands with the required `--cache synthetic.csv` and `--out <temporary-directory>` paths. Do not commit generated outputs.

Preliminary discovery on the existing local environment (`python -m unittest discover -v`) ran 64 cases in 65.017 s: 59 passed and five errored because the environment lacked `arch` (two GARCH-related cases) and a complete `tensorflow-cpu` installation (`tensorflow.python` missing, three LSTM-related cases). The clean pinned environment is being built separately; this preliminary run must not be treated as a green CI baseline. The repository CI installs all pinned requirements, runs pip check, and runs unittest discovery. Optional Chronos checkpoints are not downloaded or run for this offline inventory; their mocked tests are included.
