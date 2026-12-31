# Finthesis — Implementation backlog & milestones

**Public implementation tracker v0.2 · December 30, 2026 · Scope: reviewed Finthesis features**

> One engine. Multiple entry points. Contribute once, use everywhere.

This backlog implements the [Finthesis product vision, design and charter](ONE_PAGER.md). Prioritize real, testable components and financial backtesting before abstracting a large framework; grow the shared runtime around working examples. **One feature = one small reviewed public PR.** Individual tasks are checklist-sized units within a feature. Finthesis public interfaces and contracts are the product scope; independently governed studies, historical research code and restricted material remain separate and untouched.

## Progress tracker — single source of truth

**As of Dec 30, 2026 (Pacific time):** all **40 implementation feature PRs (#38–#77) are merged; 39/40 feature acceptance gates complete; 194/198 engineering tasks complete.** The remaining F08.4 release-approval gate is deliberately blocked pending the owner’s decision; implementation is not a formal release. Do not mark a feature done until the stated acceptance tests pass, the PR/commit is recorded, and the reviewer has accepted it. Update each checkbox, feature status, evidence/commit and milestone rollup in this document as work proceeds. Status: Not started → In progress → Review → Done; Blocked (reason required), Deferred (decision required). Track the implementation, not the design-document edits.

| Gate / milestone | Completed features | Status |
|---|---:|---|
| G0 — Preflight | 2/2 | Done |
| M1 — Component ecosystem | 9/9 | Done |
| M2 — Core contracts | 4/4 | Done |
| M3 — Execution engine | 14/14 | Done |
| M4 — Experiences | 7/7 | Done |
| G1 — Contributor & publication readiness | 3/4 | Blocked: formal release decision |

**Current wave:** implementation PRs merged; maintenance and review only. Four conditional tasks remain: F03.4.T05 licensed historical QQQ data/run; F07.5.T01 provider-specific access and rights verification; F07.7.T04 actual Chronos-Bolt checkpoint matched comparison (mock transport tested); F08.4.T05 separate formal release approval. Repository name now Finthesis by owner authorization; that does not establish naming clearance. No real market claims or package publication.

## 1. Milestone map — directly aligned with the architecture

There are **four primary implementation milestones, one per design layer**, in components-first build order. Preflight and publication readiness are cross-cutting gates, not additional architecture layers. The layer numbers refer to the design diagram, not chronology.

| Build milestone | Architecture layer | Epic(s) | Features | Exit gate |
|---|---|---|---|---|
| G0 — Preflight | Cross-cutting | E0 | 2 | Baseline captured, migration and fixtures ready |
| **M1 — Component ecosystem** | **Layer 3** | E1 | 9 (7 core + 2 optional expansion) | All six plugin families have a reference implementation; custom plugin passes contracts |
| **M2 — Core contracts** | **Layer 1** | E2 | 4 | Versioned research spec, registry, schemas and conformance; components discoverable |
| **M3 — Execution engine** | **Layer 2** | E3, E4, E5 | 14 (13 core + 1 prospective extension) | Backtest, train, infer, evaluate, shared lifecycle/artifacts; QQQ and Chronos reproducible |
| **M4 — Experiences** | **Layer 4** | E6, E7 | 7 | Python/CLI, BYO agent MCP, notebooks, shared diagnostic dashboard use same API |
| G1 — Contributor & launch readiness | Cross-cutting | E8 | 4 | Reproduction pilot, contribution process, rights review; release readiness review |

**Total: 40 feature-sized PRs / 198 individually tracked tasks / 9 epics / 4 design-layer milestones plus 2 cross-cutting gates.** The initial component skeleton includes only the minimum interfaces necessary for real implementations; M2 formalizes and stabilizes the common contract/catalog before M3. Stabilize v1 after evidence from both execution workflows. Optional live market data, extra model adapters and prospective scoring can be deferred to P1 without holding the initial layer gate.

**Priority:** G0 → M1 → M2 → M3 → M4 → G1. Within M3, backtesting/evaluation precede richer training and inference. Within M4, Python/CLI precede MCP and research UI. Parallelize independent component families after the minimal interface is agreed; merge in dependency order. Public feature PRs may merge after review; independently governed research results and data are excluded.

## E0 · Baseline and boundaries (G0 — Preflight)

#### F00.1 — Map existing repository
**Status:** Done · **Depends on:** None · **Target:** `existing repo, test commands`
**Owner:** Agent 1 · **PR/commit:** [#38](https://github.com/manthanthakker/Finthesis/pull/38) (merged 9a53ede) · **Test evidence:** synthetic CLI/API smoke and exact pinned local discovery all 64 passed; pip check clean; GitHub CI [passed](https://github.com/manthanthakker/Finthesis/actions/runs/52900087876).

- [x] F00.1.T01 — Inventory current data loaders, features, models, scorers and CLI/API entry points.
- [x] F00.1.T02 — Trace module imports and identify dependencies that tie components together.
- [x] F00.1.T03 — Record reusable adapters and migration/compatibility wrappers.
- [x] F00.1.T04 — Run baseline tests/CLI smoke and preserve exact output/limitations.

**Acceptance at implementation time:** Baseline documented; historical commands and tests ran without changes. This regression evidence does not designate those historical entry points as supported Finthesis interfaces.

**Historical preflight evidence (Dec 30, 2026):** At source commit `e6557a4613627e93f6b1619dad5282c940e60554` on Python 3.12.16, the offline validation, backtest, forecast, simulation, registry discovery, external-data listing, study help and two read-only API checks succeeded using 100 deterministic synthetic daily bars (Jan 1–Apr 10, 2022). The two matched baselines produced 10 predictions each: persistence synthetic MAE/RMSE 0.498403/0.510806 USD; moving average 1.701108/1.807140 USD. Forecast publication produced two records; paper simulation produced zero persistence trades and 0.0 return versus reference return 0.03573929627544192 under specified synthetic fill/cost assumptions. Registry discovery reported 14 model IDs, 2 data, 2 feature and 2 scorer IDs; both HTTP checks returned 200 and the persistence forecast was synthetic 130.69991186010725 USD. The preliminary unpinned discovery run passed 59/64 in 65.017 seconds; five errors arose from missing `arch` (two) and incomplete `tensorflow-cpu` (three). The subsequently pinned check passed 64/64 as recorded above. Optional Chronos weights were not downloaded; mock tests only. The full original command inventory and reproduction instructions remain in the [F00.1 historical design revision](https://github.com/manthanthakker/Finthesis/blob/9a53ede/docs/finthesis/ONE_PAGER.md); this is test provenance, not product usage documentation or actual market performance.

#### F00.2 — Fixture and compatibility harness
**Status:** Done · **Depends on:** F00.1 · **Target:** `tests/fixtures, tests/integration`
**Owner:** Agent 2 · **PR/commit:** [#39](https://github.com/manthanthakker/Finthesis/pull/39) (merged fd8edb6) · **Test evidence:** 3 targeted integration tests passed in pinned dependency env; independent cross-review approved; 14 adjacent regressions passed on host env; GitHub CI [passed](https://github.com/manthanthakker/Finthesis/actions/runs/52900519337).

- [x] F00.2.T01 — Create tiny deterministic UTC-crypto and exchange-session fixtures with known prices.
- [x] F00.2.T02 — Add calendar gaps, missing inputs and corporate-action case.
- [x] F00.2.T03 — Capture historical baseline behavior as automated comparison.
- [x] F00.2.T04 — Implement offline smoke test and verify no API keys/network/GPU needed.

**Acceptance:** Runs locally without API keys/GPU; reproducible output and migration guardrail.


## M1 · Layer 3 — Component ecosystem

### E1 · Component ecosystem

Initialize real components and minimal contracts together. The goal is not to write all financial models up front; implement representative plugins first.

#### F01.1 — Component package skeleton
**Status:** Done · **Depends on:** F00.1,F00.2 · **Target:** `core/contracts.py, components/*`
**Owner:** Agent 3 · **PR/commit:** [#40](https://github.com/manthanthakker/Finthesis/pull/40) (merged 528580e) · **Test evidence:** 15 contract tests and wrapper pinned pass; independent review DST fix verified; [CI green](https://github.com/manthanthakker/Finthesis/actions/runs/52901033642).

- [x] F01.1.T01 — Create six component subpackages with import boundaries.
- [x] F01.1.T02 — Define minimum typed DatasetProvider, Feature, Task, Model, Strategy and Evaluator protocols.
- [x] F01.1.T03 — Create common observation, train, inference, decision and evaluation context shapes.
- [x] F01.1.T04 — Add declarative manifest scaffold and example stub per family.
- [x] F01.1.T05 — Enforce public contract import boundaries with automated tests.

**Acceptance:** Core has no vendor/LLM dependency; each component family imports only public contracts.

#### F01.2 — Dataset providers
**Status:** Done · **Depends on:** F01.1 · **Target:** `components/datasets/`
**Owner:** Agent 2 · **PR/commit:** [#41](https://github.com/manthanthakker/Finthesis/pull/41) (merged 29b1f3a) · **Test evidence:** Six pinned dataset/contract test groups passed; independent cross-review approved after missing/unavailable matured bar parity regression. Optional Parquet backend not installed; mocked decoder and missing dependency tested. GitHub CI [passed](https://github.com/manthanthakker/Finthesis/actions/runs/52901409781).

- [x] F01.2.T01 — Implement synthetic fixture provider and CSV/Parquet ingestion adapter.
- [x] F01.2.T02 — Add historical UTC-daily cache adapter under Finthesis dataset contracts.
- [x] F01.2.T03 — Normalize asset/time keys, observed/available timestamps, session calendar and units.
- [x] F01.2.T04 — Define snapshot metadata, revision/hash, license and adjustment/missing policy.
- [x] F01.2.T05 — Test duplicate/invalid/missing rows, availability cutoff and deterministic snapshot hashes.

**Acceptance:** Missing/invalid data rejected; point-in-time snapshot deterministic; calendar fixtures pass.

#### F01.3 — Technical features
**Status:** Done · **Depends on:** F01.1,F01.2 · **Target:** `components/features/`
**Owner:** Agent 3 · **PR/commit:** [#42](https://github.com/manthanthakker/Finthesis/pull/42) (merged 6e388a5) · **Test evidence:** 28 focused stdlib indicator/core cases plus 7 integrated pinned groups passed; independent cross-review approved; GitHub CI [passed](https://github.com/manthanthakker/Finthesis/actions/runs/52901833209).

- [x] F01.3.T01 — Implement lagged returns and rolling SMA/EMA with exact window semantics.
- [x] F01.3.T02 — Implement MACD/RSI/volume features using available rows only.
- [x] F01.3.T03 — Define warm-up, missing/invalid input and finite output behavior.
- [x] F01.3.T04 — Declare manifest params, input/output and availability per feature.
- [x] F01.3.T05 — Compare golden vectors and assert injected future rows cannot alter past features.

**Acceptance:** Feature output matches hand-calculated fixtures; future data injection test fails safely.

#### F01.4 — Tasks and targets
**Status:** Done · **Depends on:** F01.1,F01.2 · **Target:** `components/tasks/`
**Owner:** Agent 1 · **PR/commit:** [#43](https://github.com/manthanthakker/Finthesis/pull/43) (merged 6f83e1d) · **Test evidence:** 27 focused task/core cases + 8 pinned integrated groups passed, independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52902265120).

- [x] F01.4.T01 — Define return target and direction probability task IDs.
- [x] F01.4.T02 — Specify horizon type (UTC vs exchange sessions) and target/settlement timestamp.
- [x] F01.4.T03 — Construct labels independently from prediction context.
- [x] F01.4.T04 — Declare output schema and applicable metrics for each task.
- [x] F01.4.T05 — Test weekends/holidays, horizon boundaries and label eligibility at cutoff.

**Acceptance:** BTC day vs equity session alignment correct; labels are unavailable before settlement.

#### F01.5 — Baseline model adapters
**Status:** Done · **Depends on:** F01.1,F01.4 · **Target:** `components/models/`
**Owner:** Agent 1 · **PR/commit:** [#44](https://github.com/manthanthakker/Finthesis/pull/44) (merged eeee3e2) · **Test evidence:** 37 focused pinned cases and 9 integrated groups passed; independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52902730503).

- [x] F01.5.T01 — Implement persistence and historical mean/simple baseline with pinned semantics.
- [x] F01.5.T02 — Wrap rather than rewrite existing tree model behind fit/predict API.
- [x] F01.5.T03 — Declare feature requirements, supported tasks, output types and optional extras.
- [x] F01.5.T04 — Ensure prediction indexed by origin/horizon with explicit failure reason.
- [x] F01.5.T05 — Test deterministic tiny train/infer runs including unsupported and nonfinite output.

**Acceptance:** Each runs against tiny fixtures; prediction types and missing/failed values explicit.

#### F01.6 — Strategy plugins
**Status:** Done · **Depends on:** F01.1,F01.3 · **Target:** `components/strategies/`
**Owner:** Agent 3 · **PR/commit:** [#45](https://github.com/manthanthakker/Finthesis/pull/45) (merged 447c155) · **Test evidence:** 24 focused strategy/core cases, 13 technical-feature regressions and 10 pinned integrated groups passed; independent warm-up boundary review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52903141415).

- [x] F01.6.T01 — Define decision context and target position/weight type.
- [x] F01.6.T02 — Implement cash and buy-and-hold reference signal rules.
- [x] F01.6.T03 — Implement SMA long/cash rule with explicit threshold and warm-up.
- [x] F01.6.T04 — Separate signal generation from fills and actual trading.
- [x] F01.6.T05 — Golden test signals at crossovers, missing data and no future dependency.

**Acceptance:** Hand-specified decisions match expected positions; no direct trade submission.

#### F01.7 — Evaluator plugins
**Status:** Done · **Depends on:** F01.1,F01.4 · **Target:** `components/evaluators/`
**Owner:** Agent 3 · **PR/commit:** [#46](https://github.com/manthanthakker/Finthesis/pull/46) (merged 7779322) · **Test evidence:** Focused forecast/portfolio evaluator, task and contract regressions passed; all M1 core components integrated in pinned environment, independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52903575034).

- [x] F01.7.T01 — Implement forecast MAE and direction metric with input validation.
- [x] F01.7.T02 — Implement simulated return, volatility, drawdown, turnover and costs.
- [x] F01.7.T03 — Declare metric units, score direction, minimum samples and missing policy.
- [x] F01.7.T04 — Test known numerical examples with independent calculations.
- [x] F01.7.T05 — Reject mismatched indices, nonfinite values and missing assumptions.

**Acceptance:** Matches hand-calculated fixtures; invalid/mismatched cohort rejected.

#### F07.5 — Live market provider adapter (P1 extension)
**Status:** Done · **Depends on:** F01.2,F02.4 · **Target:** `components/datasets/market_provider.py`
**Owner:** Agent 2 · **PR/commit:** [#71](https://github.com/manthanthakker/Finthesis/pull/71) (merged 072b110) · **Test evidence:** Provider primary documentation verified, opt-in raw Alpaca capture and private receipt-time vintage cache, credential separation, bounded timeout/pages, no symlinks or corrupt cache collisions, offline snapshots and DST/civil-day semantics tested by mock transport. Actual user entitlements/rights/access not confirmed; no live request or credential access; independent review approved; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52916236087); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52916236122).

- [ ] F07.5.T01 — Confirm provider terms, access and applicable price-adjustment rules.
- [x] F07.5.T02 — Implement one authorized provider adapter with scoped credentials and timeout handling.
- [x] F07.5.T03 — Cache versioned as-of snapshots and validate coverage, timestamps and corporate actions.
- [x] F07.5.T04 — Document usage restrictions and opt-in network configuration.
- [x] F07.5.T05 — Mock provider in offline fixtures; real network smoke only with authorization.

**Acceptance:** Explicit point-in-time snapshots; offline test fixtures; no redistribution without rights.

#### F07.7 — Optional model ecosystem expansion (P1 extension)
**Status:** Done · **Depends on:** F01.5,F05.4 · **Target:** `components/models/optional/`
**Owner:** Agent 3 · **PR/commit:** [#73](https://github.com/manthanthakker/Finthesis/pull/73) (merged 5fb65d4) · **Test evidence:** Pinned Apache-2.0 local-only Chronos-Bolt Tiny adapter, checked publisher safetensors/config hashes and optional source API; causal contiguous UTC daily sequence and exact target, model/mock distinction, catalog integration and matched six-origin mock fixture tests passed. True model checkpoint/backend absent: actual comparison unverified, conformance explicitly lists optional model untested; independent review approved; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52917707808); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52917707755).

- [x] F07.7.T01 — Choose one optional foundation/LLM/diffusion adapter with rights and benchmark rationale.
- [x] F07.7.T02 — Implement compatible input/output wrapper and dependency-extra declaration.
- [x] F07.7.T03 — Add pinned version, license, compute budget and data-cutoff metadata.
- [ ] F07.7.T04 — Run contract tests and controlled matched baseline comparison.
- [x] F07.7.T05 — Record next additional model as separately approved feature, not a bundled unreviewed PR.

**Acceptance:** Each separate reviewed feature PR with license and comparable baseline experiment; no forced dependencies.


**M1 checkpoint:** all six component types plus real reference implementations; no agent or UI dependency. Feature work F01.2–F01.7 may proceed in parallel once F01.1's minimal contracts are accepted.

## M2 · Layer 1 — Core contracts

### E2 · Research specification and plugin discovery

#### F02.1 — Manifest & registry
**Status:** Done · **Depends on:** F01.1 · **Target:** `core/registry.py, core/schemas.py`
**Owner:** Agent 2 · **PR/commit:** [#47](https://github.com/manthanthakker/Finthesis/pull/47) (merged 71bc70d) · **Test evidence:** Registry and core contract tests, catalog integration for all 20 built-ins and independent SemVer review passed; pinned M1/M2 preview full suite 83/83 passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52904005438).

- [x] F02.1.T01 — Define namespaced manifest ID, version, kind, capabilities and parameter schema.
- [x] F02.1.T02 — Add built-in catalog registration and lookup by kind/ID/version.
- [x] F02.1.T03 — Validate compatibility, license metadata and duplicates without importing arbitrary code.
- [x] F02.1.T04 — Expose discovery and inspect payload with scoped dependencies/resources.
- [x] F02.1.T05 — Test deterministic ordering, unknown IDs, version mismatch and duplicate IDs.

**Acceptance:** Duplicate/incompatible plugins rejected; discovery requires no execution of arbitrary code.

#### F02.2 — Typed ResearchSpec
**Status:** Done · **Depends on:** F01.1 · **Target:** `core/research_spec.py`
**Owner:** Agent 1 · **PR/commit:** [#48](https://github.com/manthanthakker/Finthesis/pull/48) (merged 54398e4) · **Test evidence:** Canonical research spec tests, exact SemVer and numeric fingerprint regression plus catalog integration passed; independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52904358942).

- [x] F02.2.T01 — Define common versioned JSON-serializable envelope, as-of/timezone/seed/budget.
- [x] F02.2.T02 — Create discriminator-specific backtest/train/infer/evaluate/benchmark/hypothesis fields.
- [x] F02.2.T03 — Reject incompatible combinations, unknown required fields and unsafe defaults.
- [x] F02.2.T04 — Implement canonical serialization and stable fingerprint excluding volatile metadata.
- [x] F02.2.T05 — Round-trip example specs and compare deterministic hashes.

**Acceptance:** Invalid combinations and time ranges fail; identical specs serialize/hash consistently.

#### F02.3 — Composition validation
**Status:** Done · **Depends on:** F02.1,F02.2 · **Target:** `core/validation.py`
**Owner:** Agent 3 · **PR/commit:** [#49](https://github.com/manthanthakker/Finthesis/pull/49) (merged f95a627) · **Test evidence:** Composition and registry tests, exact task cohort/default normalization, explicit calendar/license/metric compatibility and negative regressions passed; independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52904714761).

- [x] F02.3.T01 — Resolve exact component versions, data snapshots and task/output compatibility.
- [x] F02.3.T02 — Validate required params, dates/calendar, data rights and resource/network declarations.
- [x] F02.3.T03 — Return canonical validated spec with actionable errors/warnings and requirements.
- [x] F02.3.T04 — Implement validate-only dry run without model fit or data downloads.
- [x] F02.3.T05 — Test incompatible model/task, malformed ranges and missing components.

**Acceptance:** Custom plugin becomes composable without code changes in engine or interfaces.

#### F02.4 — Component conformance kit
**Status:** Done · **Depends on:** F02.1,F02.3 · **Target:** `tests/contracts, core/catalog.py`
**Owner:** Agent 1 + Agent 3 · **PR/commit:** [#50](https://github.com/manthanthakker/Finthesis/pull/50) (merged 9ea7965) · **Test evidence:** All 20 built-ins plus a custom model passed fixture-driven conformance; exact version and provider scope negatives passed; pinned optional backend skip intentional, separate real timezone-aware Parquet/CSV parity passed; independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52905112886).

- [x] F02.4.T01 — Create universal manifest and schema tests for each component kind.
- [x] F02.4.T02 — Conformance-check shape/index, finite values, time safety and declared determinism.
- [x] F02.4.T03 — Check minimal dependency imports; optional extras fail gracefully.
- [x] F02.4.T04 — Generate component catalog with test/health status.
- [x] F02.4.T05 — Demonstrate a new feature added without engine or UI modifications.

**Acceptance:** Example new feature independently passes contract tests and appears in catalog.


**Dependencies:** F01.1→F02.1/2; F02.1+2→F02.3, F02.4. Iterate contracts with examples; don't freeze SDK v1 until M4–M5.

**M2 checkpoint:** validated spec, registry, schemas and plugin conformance are ready to drive the engine.

## M3 · Layer 2 — Execution engine

### E3 · Backtest and strategy evaluation

#### F03.1 — Historical replay
**Status:** Done · **Depends on:** F01.2,F01.6,F02.3 · **Target:** `engine/backtest/replay.py`
**Owner:** Agent 2 + Agent 3 · **PR/commit:** [#51](https://github.com/manthanthakker/Finthesis/pull/51) (merged c4fe987) · **Test evidence:** Chronological replay, as-of isolation, next tradable open and complete-session terminal boundary tests passed; independently reviewed with accounting integration smoke, pinned combined preview 88 groups with one expected optional skip; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52905533004).

- [x] F03.1.T01 — Implement chronological session/UTC iteration and warm-up window.
- [x] F03.1.T02 — Create as-of feature/decision slice at each origin.
- [x] F03.1.T03 — Separate decision from future tradable execution timestamps.
- [x] F03.1.T04 — Handle holidays, data gaps and unavailable features without accidental forward fill.
- [x] F03.1.T05 — Test replay invariance to future rows and no execution on closed sessions.

**Acceptance:** No peek into future; next tradable session behavior on holidays and gaps.

#### F03.2 — Simulated fills and accounting
**Status:** Done · **Depends on:** F03.1 · **Target:** `engine/backtest/accounting.py`
**Owner:** Agent 3 · **PR/commit:** [#52](https://github.com/manthanthakker/Finthesis/pull/52) (merged 224ecdd) · **Test evidence:** Hand-checked Decimal next-open fills, fees/slippage, tick/lot rounding, dividends/splits/cash yield and no future close sizing; independent review and complete-session replay/accounting integration smoke passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52905884709).

- [x] F03.2.T01 — Implement cash/position state and target-weight-to-order simulation.
- [x] F03.2.T02 — Apply next tradable open fill, price/quantity rounding and explicit cost/slippage.
- [x] F03.2.T03 — Account for dividends/splits and optional cash yield under declared policy.
- [x] F03.2.T04 — Enforce exposure/leverage policy and record fills, turnover, cash and equity ledger.
- [x] F03.2.T05 — Validate hand-calculated accounting and no same-bar execution.

**Acceptance:** Hand-checked accounting fixtures, no same-bar lookahead, explicit assumptions.

#### F03.3 — Portfolio metrics and benchmarks
**Status:** Done · **Depends on:** F03.2,F01.7 · **Target:** `engine/backtest/metrics.py`
**Owner:** Agent 2 · **PR/commit:** [#53](https://github.com/manthanthakker/Finthesis/pull/53) (merged ee8669e) · **Test evidence:** Hand-computed net-equity and cost goldens, declared annualization and risk-free policy, incomplete periods and zero-volatility handling; matched cash and full-investment benchmarks; focused and pinned regression tests and independent review passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52906272679).

- [x] F03.3.T01 — Connect evaluator plugins to equity/return ledger.
- [x] F03.3.T02 — Calculate annualization and CAGR with declared calendar.
- [x] F03.3.T03 — Add drawdown, volatility, Sharpe, exposure, turnover and fees.
- [x] F03.3.T04 — Run buy-and-hold/cash on identical dates and assumptions.
- [x] F03.3.T05 — Test independent golden figures, missing periods and zero-volatility edge case.

**Acceptance:** Expected toy results exact within tolerance; include incomplete periods and data flags.

#### F03.4 — QQQ SMA reference workflow
**Status:** Done · **Depends on:** F03.1,F03.2,F03.3 · **Target:** `examples/qqq_sma/, tests/integration`
**Owner:** Agent 1 · **PR/commit:** [#54](https://github.com/manthanthakker/Finthesis/pull/54) (merged 1722a00) · **Test evidence:** Synthetic 150-session SMA reference, 149 warm-up and 16 complete valuation sessions, independent golden fills and equity, deterministic comparison/chart, terminal partial session omitted; offline tests and independent review passed; historical licensed example not run because authorized data not verified; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52906682642).

- [x] F03.4.T01 — Create structured 150-session SMA long/cash QQQ example incl warm-up and rules.
- [x] F03.4.T02 — Run offline synthetic equity fixture and confirm baseline decisions/fills.
- [x] F03.4.T03 — Pin cost/corporate-action policy, date range and buy-and-hold comparison.
- [x] F03.4.T04 — Generate equity/drawdown comparison artifact using known fixture.
- [ ] F03.4.T05 — If authorized data is available, run licensed historical example and label data coverage.

**Acceptance:** Fully reproducible experiment and comparative chart; no model training required.


**M3 backtest sub-gate:** one feature can be registered and used by a realistic strategy backtest without changing the engine. Pricing and returns are not guaranteed; data provider terms verified before real data.

### E4 · Shared execution runtime and evidence

#### F04.1 — Plan compiler
**Status:** Done · **Depends on:** F02.3,F03.4 · **Target:** `engine/runtime/planner.py`
**Owner:** Agent 1 · **PR/commit:** [#55](https://github.com/manthanthakker/Finthesis/pull/55) (merged 5fa83ad) · **Test evidence:** Canonical typed stage DAG, exact normalized bindings, trusted registry recompilation, code+input-bound reuse identity, matched hypothesis policy; QQQ reference plan has no fit/labels stages; focused and integrated tests plus independent review passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52907090361).

- [x] F04.1.T01 — Map each research kind to typed stage DAG with explicit inputs/outputs.
- [x] F04.1.T02 — Resolve versioned plugin IDs, data snapshot and budgets.
- [x] F04.1.T03 — Create immutable plan hash and idempotency key.
- [x] F04.1.T04 — Reject invalid stage dependencies and unsupported capabilities.
- [x] F04.1.T05 — Assert backtest has no training stage and equivalent specs produce equivalent plan.

**Acceptance:** Canonical immutable plan; backtest workflow no training stage.

#### F04.2 — Local executor and job lifecycle
**Status:** Done · **Depends on:** F04.1 · **Target:** `engine/runtime/executor.py`
**Owner:** Agent 3 · **PR/commit:** [#56](https://github.com/manthanthakker/Finthesis/pull/56) (merged 629cd24) · **Test evidence:** Trusted registry/code/input identity, atomic durable lifecycle, exact stage kinds/ports, cooperative cancellation/time and cost, cumulative per-run and arm retry budgets, provenance and scoped dataset identity verified; focused and integrated regressions and independent reviews passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52907523185).

- [x] F04.2.T01 — Implement local synchronous executor with durable run IDs and lifecycle.
- [x] F04.2.T02 — Record queued/running/succeeded/failed/cancelled transitions.
- [x] F04.2.T03 — Add bounded resource/time budgets and cancellation checks.
- [x] F04.2.T04 — Handle retries/idempotency and preserve failures without silently rerunning.
- [x] F04.2.T05 — Test cancellation, timeout, error propagation and duplicate submission.

**Acceptance:** Retry does not duplicate run or erase failure; timeout/cancel fixtures.

#### F04.3 — Artifact/provenance store
**Status:** Done · **Depends on:** F04.1,F04.2 · **Target:** `engine/artifacts/`
**Owner:** Agent 2 · **PR/commit:** [#57](https://github.com/manthanthakker/Finthesis/pull/57) (merged cffb3e0) · **Test evidence:** Strict typed immutable artifact checksums, terminal per-attempt manifests and rebuildable index, checkpoint/data/code/source provenance, exact stage graph and metric source validation on write and load, corruption/secret/collision/retry tests; independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52907915409).

- [x] F04.3.T01 — Define typed RunManifest, PredictionRecord, metric and evidence schemas.
- [x] F04.3.T02 — Persist atomic immutable artifacts with checksums and code/data/model/spec versions.
- [x] F04.3.T03 — Record fit cutoff, origins/targets, failures, budgets and resource usage.
- [x] F04.3.T04 — Implement rebuildable run index and secret-redaction checks.
- [x] F04.3.T05 — Test corrupt/duplicate/nonfinite artifacts, crash-safe writes and deterministic fingerprints.

**Acceptance:** Run can be audited/reproduced; invalid/nonfinite predictions rejected.

#### F04.4 — Comparison/report API
**Status:** Done · **Depends on:** F04.3,F03.3 · **Target:** `engine/evaluation/comparison.py`
**Owner:** Agent 3 · **PR/commit:** [#58](https://github.com/manthanthakker/Finthesis/pull/58) (merged 78bbb52) · **Test evidence:** Read-only verified immutable saved artifacts, exact task/evaluator/label/portfolio policy and cohort, explicit failure outcomes and unavailable deltas, reproducible plots without rerun; negative and regression tests plus independent review passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52908330715).

- [x] F04.4.T01 — Load existing result artifacts and verify task/horizon/calendar alignment.
- [x] F04.4.T02 — Join matched cohorts and preserve skipped/failed predictions.
- [x] F04.4.T03 — Produce comparative metrics, uncertainty placeholders and explanatory warnings.
- [x] F04.4.T04 — Generate data-backed report card, equity and prediction plots from saved evidence.
- [x] F04.4.T05 — Reject incompatible run IDs and verify no hidden training on read.

**Acceptance:** Reads existing artifacts without recomputation; incompatible runs fail with typed errors.


**Dependency:** the M3 backtest sub-gate proves semantics first; the runtime sub-gate extracts shared orchestration around a working flow, rather than writing a generic scheduler before any experiment works.

### E5 · Model training, inference and evaluation

#### F05.1 — Point-in-time split protocol
**Status:** Done · **Depends on:** F01.4,F02.3,F01.2 · **Target:** `engine/training/splits.py`
**Owner:** Agent 2 · **PR/commit:** [#59](https://github.com/manthanthakker/Finthesis/pull/59) (merged 29cd28b) · **Test evidence:** Chronological train/validation/calibration/test folds; purged target overlap, settled training labels, heldout sealing, immutable validated standardization and isolated transform state; negative leakage and regression tests passed, independent review approved; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52908706037).

- [x] F05.1.T01 — Implement chronological train/validation/calibration/test folds.
- [x] F05.1.T02 — Purge target horizon overlap and enforce settled train labels.
- [x] F05.1.T03 — Fit feature transforms only inside training fold.
- [x] F05.1.T04 — Materialize separate prediction context with no labels or future observations.
- [x] F05.1.T05 — Inject deliberate leakage and verify rejection including sealed holdout access.

**Acceptance:** Leakage regression suite; sealed test labels absent from fit/predict context.

#### F05.2 — Train + infer pipeline
**Status:** Done · **Depends on:** F04.2,F04.3,F05.1,F01.5 · **Target:** `engine/training/, engine/inference/`
**Owner:** Agent 1 · **PR/commit:** [#60](https://github.com/manthanthakker/Finthesis/pull/60) (merged a80cb48) · **Test evidence:** Durable synthetic train/checkpoint/restore/infer pipeline, no hidden fit/labels on inference, per-origin frozen PIT snapshots and exact scoped binding/recipe/calendar/task checks, failed-origin records, repeat artifact identity; focused tests, offline CLI and independent review passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52909192402).

- [x] F05.2.T01 — Resolve model and task adapters, fit only on permitted train context.
- [x] F05.2.T02 — Save versioned model artifact and checkpoint metadata.
- [x] F05.2.T03 — Implement offline/historical inference with as-of input context.
- [x] F05.2.T04 — Validate/store point/quantile predictions via shared schema.
- [x] F05.2.T05 — Run tiny CPU example and compare reproducibility across repeat executions.

**Acceptance:** Same prediction record schema on historical and offline inference; no future data.

#### F05.3 — Chronos adapter and fine-tune example
**Status:** Done · **Depends on:** F05.2 · **Target:** `components/models/chronos.py, examples/chronos/`
**Owner:** Agent 1 · **PR/commit:** [#61](https://github.com/manthanthakker/Finthesis/pull/61) (merged e5e3311) · **Test evidence:** Pinned Apache-2.0 Chronos-2 model/package source and safe local-only LoRA codec; explicit PIT sequence, optional dependencies and budget. Durable synthetic comparison verified real persistence/tree and clearly labeled mocked Chronos zero-shot/LoRA (real weights/backend not installed, real model quality unverified); focused and integration tests plus independent source/API review passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52909706373).

- [x] F05.3.T01 — Verify model/revision licensing and optional dependency installation path.
- [x] F05.3.T02 — Wrap pinned zero-shot inference with declared quantiles and horizon units.
- [x] F05.3.T03 — Define fine-tune configuration, training-only context and resource envelope.
- [x] F05.3.T04 — Implement small example against persistence/tree/zero-shot controls.
- [x] F05.3.T05 — Verify smoke tests; explicitly label costly GPU and full-scale runs as optional.

**Acceptance:** Small reproducible example; paid/GPU runs not obligatory for CI; explicit failure if unavailable.

#### F05.4 — Independent evaluation
**Status:** Done · **Depends on:** F05.2,F01.7,F04.4 · **Target:** `engine/evaluation/`
**Owner:** Agent 2 · **PR/commit:** [#62](https://github.com/manthanthakker/Finthesis/pull/62) (merged 6bd6bcb) · **Test evidence:** Frozen evaluation policy and exact settled labels, point/probability/quantile metrics (approximate CRPS explicitly), paired origin-cluster bootstrap with matched cohort and failure counts; independently verify canonical reports/CI and resource provenance on persistence; constant-effect percentile regression passed; independent review and integration tests passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52910152891).

- [x] F05.4.T01 — Join prediction records to matured target labels and matched origin/horizon cohort.
- [x] F05.4.T02 — Compute task-appropriate MAE bps, Brier, CRPS/pinball and coverage.
- [x] F05.4.T03 — Report paired deltas, sample count and uncertainty under frozen metric policy.
- [x] F05.4.T04 — Record latency/resource cost, failed fits and missing predictions.
- [x] F05.4.T05 — Verify no label access prior to settlement, cohort mismatch and negative results retained.

**Acceptance:** Report uncertainty, sample sizes, missing forecasts, negative results and comparable baselines.

#### F05.5 — Hypothesis group & ablations
**Status:** Done · **Depends on:** F05.4,F04.4 · **Target:** `core/hypothesis.py, engine/evaluation/`
**Owner:** Agent 3 · **PR/commit:** [#63](https://github.com/manthanthakker/Finthesis/pull/63) (merged 47ba976) · **Test evidence:** Immutable prereg protocol freezes roles, seed, budgets, exact plan/code/binding and expected cohort; first-terminal attempt policy, atomic official decision pointer, verify numerical paired evidence at finalization, preserve failed/null/negative outcomes; independent review and tests passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52910550595).

- [x] F05.5.T01 — Define hypothesis group manifest and versioned protocol with baseline/candidates.
- [x] F05.5.T02 — Add ablation/placebo, seeds, primary outcome and budget.
- [x] F05.5.T03 — Freeze held-out cohort before execution and prevent selection from sealed labels.
- [x] F05.5.T04 — Link group run IDs and generate result card with limitations.
- [x] F05.5.T05 — Test failed candidate, null result and reproducible group fingerprint.

**Acceptance:** Reproducible result card; no automatic promotion based on hindsight or sealed labels.

#### F07.6 — Live inference and prospective evaluation (P1 extension)
**Status:** Done · **Depends on:** F04.3,F05.2,F05.4,F07.5 · **Target:** `engine/inference/live.py, engine/evaluation/settlement.py`
**Owner:** Agent 2 · **PR/commit:** [#72](https://github.com/manthanthakker/Finthesis/pull/72) (merged 62bd89e) · **Test evidence:** Generic opt-in prospective protocol tested with mock captured provider and trusted clock: frozen actual-time registration/issue slots, immutable pretarget predictions, no retroactive live backfill, sealed final cutoff, exact receipt/target/metric verification without refresh; shared PIT parser integration and independent review passed; no live calls/orders or private study changes; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52916951745); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52916951806).

- [x] F07.6.T01 — Create authorized as-of-live inference context from provider snapshot.
- [x] F07.6.T02 — Commit timestamped predictions and pinned weights before future outcomes.
- [x] F07.6.T03 — Track maturity/settled_at and score only eligible immutable predictions.
- [x] F07.6.T04 — Support sealed interim protocol, distinguish backfilled/historical records.
- [x] F07.6.T05 — Test no future-data access, immutable forecasts, resumption and no real trade capability.

**Acceptance:** No historical backfill counted as live; no execution of real orders.


**M3 checkpoint:** demonstrate QQQ strategy (no ML) and user-data Chronos train/infer/eval with a shared spec envelope and artifact format; compare against simple baselines, not just existing performance.

## M4 · Layer 4 — Experiences

### E6 · Python SDK and CLI

#### F06.1 — Public Python facade
**Status:** Done · **Depends on:** F04.4,F05.5,F02.4 · **Target:** `sdk/`
**Owner:** Agents 1 and 2 · **PR/commit:** [#64](https://github.com/manthanthakker/Finthesis/pull/64) (merged 498904b) · **Test evidence:** Actual QQQ three-arm SDK runtime parity with direct reference, preregistered portfolio hypothesis, train/checkpoint/infer/independent evaluate workflows, typed refs/errors and saved reports; registered quantile path and complete policy/cohort reviewed; pinned SDK and integration tests passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52911458579).

- [x] F06.1.T01 — Expose typed discover, describe, validate and plan methods.
- [x] F06.1.T02 — Expose submit/status/cancel, list/get artifacts and compare/report methods.
- [x] F06.1.T03 — Add consistent public errors and capability serialization.
- [x] F06.1.T04 — Document stable extension and research spec import paths.
- [x] F06.1.T05 — Test end-to-end Python facade delegates to same runtime without duplicate code.

**Acceptance:** SDK invokes engine only; no reimplementation of logic.

#### F06.2 — CLI & config files
**Status:** Done · **Depends on:** F06.1 · **Target:** `experiences/cli/`
**Owner:** Agent 3 · **PR/commit:** [#65](https://github.com/manthanthakker/Finthesis/pull/65) (merged 584b9bd) · **Test evidence:** Actual clean-checkout CLI prepare-demo/run and SDK independent parity for exact run/artifact IDs; strict versioned JSON and safe optional YAML, structured errors, source-bound code identity, no hidden network/model loading; tests and independent review passed; [CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52912109036).

- [x] F06.2.T01 — Create CLI commands for catalog, describe, validate, run and status.
- [x] F06.2.T02 — Add inspect, cancel, compare/report commands and output/error behavior.
- [x] F06.2.T03 — Parse versioned JSON/YAML spec or config under validation.
- [x] F06.2.T04 — Implement machine-readable JSON with stable exit codes.
- [x] F06.2.T05 — Compare CLI to SDK on deterministic same-spec fixture.

**Acceptance:** CLI and SDK execute equivalent specs with same metrics and deterministic artifact fingerprint.

#### F06.3 — Packaging and offline quickstart
**Status:** Done · **Depends on:** F06.1,F06.2 · **Target:** `pyproject.toml, examples/quickstart`
**Owner:** Agent 1 · **PR/commit:** [#66](https://github.com/manthanthakker/Finthesis/pull/66) (merged 4ca3b93) · **Test evidence:** Actual zero-dependency local wheel installed no-index/no-deps into two fresh isolated Python 3.12 environments outside checkout; offline backtest and forecast train/infer/eval ran (about 1s/3s, 25–27MB peak); optional pinned extras, installed CLI/source hash parity, historical regression tests and independent review passed; no package publication; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52912674885); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52912674985).

- [x] F06.3.T01 — Define CPU-only base dependency and optional model/MCP/dashboard extras.
- [x] F06.3.T02 — Write minimal offline installation and two runnable examples.
- [x] F06.3.T03 — Add package/import, fresh-venv smoke and historical regression CI tests.
- [x] F06.3.T04 — Measure quickstart time and record resource limits.
- [x] F06.3.T05 — Verify no paid LLM, data credentials or GPU required for baseline.

**Acceptance:** Fresh environment runs offline starter without data keys or paid LLM; measure quickstart latency.


### E7 · Agent, research and observability experiences

#### F07.1 — Local MCP server
**Status:** Done · **Depends on:** F06.1,F06.2 · **Target:** `experiences/mcp/`
**Owner:** Agent 2 · **PR/commit:** [#67](https://github.com/manthanthakker/Finthesis/pull/67) (merged d1c3a32) · **Test evidence:** Actual pinned optional official MCP 1.30.0 stdio initialization, 13-tool discovery, scoped plan/submit/status/cancel and artifact/report parity vs independent SDK and CLI; default execution disabled, bounded output and operator authorization; actual optional tests and independent review passed; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52913277071); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52913277060).

- [x] F07.1.T01 — Implement local tool server exposing catalog/describe/validate and schemas.
- [x] F07.1.T02 — Expose authorized run/status/cancel with idempotency and bounded outputs.
- [x] F07.1.T03 — Add results/compare/report tools using artifact IDs and pagination.
- [x] F07.1.T04 — Enforce scope, data permissions, no arbitrary shell/plugin install/spend/real orders.
- [x] F07.1.T05 — Test MCP and CLI/SDK same fixture spec and error responses.

**Acceptance:** External compatible agent discovers registered plugins; equivalent CLI/MCP spec results.

#### F07.2 — BYO agent workflow
**Status:** Done · **Depends on:** F07.1,F03.4 · **Target:** `experiences/agent_examples/`
**Owner:** Agent 2 · **PR/commit:** [#68](https://github.com/manthanthakker/Finthesis/pull/68) (merged 51b8b46) · **Test evidence:** Actual official MCP deterministic external client completed 15/15 tool calls on identical 16-period synthetic QQQ SMA/cash/hold experiment; assumptions, approved configuration, immutable metrics/trace/SVG and explicit negative result, credential env omission verified; independently rerun with real stdio; no hosted LLM/market data; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52913922510); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52913922530).

- [x] F07.2.T01 — Document bring-your-own agent setup and user-owned LLM keys.
- [x] F07.2.T02 — Create provider-neutral tool instructions for clarify→validate→execute→evidence.
- [x] F07.2.T03 — Implement QQQ example including explicit entry/exit and costs assumptions.
- [x] F07.2.T04 — Capture reproducible tool trace with redacted secrets, status and report IDs.
- [x] F07.2.T05 — Test a compatible external agent (or deterministic fixture client) without hosted LLM.

**Acceptance:** Nontechnical test user asks backtest, sees assumptions and evidence; no hosted LLM.

#### F07.3 — Research notebooks and evidence reports
**Status:** Done · **Depends on:** F06.1,F05.5 · **Target:** `experiences/notebooks/`
**Owner:** Agent 3 · **PR/commit:** [#69](https://github.com/manthanthakker/Finthesis/pull/69) (merged 53258ad) · **Test evidence:** Two genuine notebooks, offline synthetic custom CSV and feature/model/JSON codec, SDK train/checkpoint+infer/eval, persistence/ablation and prereg negative result, saved JSON/SVG. Every actual notebook code cell executed in fresh subprocess/workspace and independently re-run; Jupyter UI not installed/rendered; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52914646928); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52914646937).

- [x] F07.3.T01 — Create notebook for custom data/model training and baseline comparison.
- [x] F07.3.T02 — Create feature ablation and hypothesis preregistration example.
- [x] F07.3.T03 — Expose artifact load, matched cohorts and evidence plots via SDK.
- [x] F07.3.T04 — Export reproducible report and include assumptions/negative outcomes.
- [x] F07.3.T05 — Verify notebooks run using offline fixtures without copying engine logic.

**Acceptance:** Researcher uses same registry/runtime without building an agent.

#### F07.4 — Shared diagnostics dashboard
**Status:** Done · **Depends on:** F04.3,F02.4,F06.1,F07.1 · **Target:** `experiences/dashboard/`
**Owner:** Agent 1 · **PR/commit:** [#70](https://github.com/manthanthakker/Finthesis/pull/70) (merged a17977a) · **Test evidence:** Static read-only local dashboard from verified catalog/run/manifest/evidence, cost/exposure/drawdown, prediction/label charts, saved comparison/hypothesis and allowlisted redacted operator trace; actual QQQ 15-call trace, zero writes/network, fresh installed wheel entrypoint, integration tests and independent review passed; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52915547363); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52915547244).

- [x] F07.4.T01 — Implement shared catalog and conformance status view.
- [x] F07.4.T02 — Add runtime/job status and backtest diagnostics (costs/exposure/drawdown).
- [x] F07.4.T03 — Add prediction, baseline comparison and hypothesis views from artifacts.
- [x] F07.4.T04 — Add SDK/CLI and MCP tool status/trace with credential redaction.
- [x] F07.4.T05 — Test read-only dashboard against same run IDs, errors and incomplete results.

**Acceptance:** Same source of truth across views; failures, assumptions and provenance visible.


**M4 checkpoint:** bring-your-own agent can run backtest and inspect results; researchers use custom models/data; live predictions timestamped correctly. The agent/tool host never requires hosting an LLM.

## G1 · Cross-cutting readiness gate

### E8 · Contributor ecosystem and launch readiness

#### F08.1 — Contributor scaffolds and docs
**Status:** Done · **Depends on:** M1,M2,M4 · **Target:** `docs/contributing, templates/`
**Owner:** Agent 3 · **PR/commit:** [#74](https://github.com/manthanthakker/Finthesis/pull/74) (merged 4cce0d5) · **Test evidence:** All six plugin-family scaffolds and concise contribution guide, typed manifest/fixture/rights/optional-dependency requirements, independent custom feature registered and actual SDK execution without core changes; golden fail-closed tests and independent review passed; Initial hosted discovery found an import-path issue in the standalone template; fixed source-checkout discovery, reverified without PYTHONPATH; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52920426279); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52920426286).

- [x] F08.1.T01 — Create plugin scaffold per supported component family.
- [x] F08.1.T02 — Document manifest/schema, fixture/test conventions and capability examples.
- [x] F08.1.T03 — Add model/data licensing and optional-dependency checklist.
- [x] F08.1.T04 — Write one-feature contribution guide and sample custom feature.
- [x] F08.1.T05 — Verify clean contributor can register feature without engine changes.

**Acceptance:** First-time contributor registers a new feature with no core changes.

#### F08.2 — Governance and review gates
**Status:** Done · **Depends on:** F02.4,F08.1 · **Target:** `docs/ governance, CI`
**Owner:** Agent 3 · **PR/commit:** [#75](https://github.com/manthanthakker/Finthesis/pull/75) (merged d56ac2e) · **Test evidence:** PR/RFC templates, structural protected-path routing and migration metadata gate, reviewed base dependency/gate provisioning; read-only token, pinned checkout without credentials, nonroot bounded offline container execution. Focused simulated governance and contributor tests, YAML/shell validation and independent review passed; hosted Docker CI required, no branch protection changes; Initial hosted package CI found a non-executable temporary mount; explicitly permit temporary venv executables while retaining other container isolation; targeted tests reverified; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52921751811); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52921751837).

- [x] F08.2.T01 — Define component PR template with ownership and conformance tests.
- [x] F08.2.T02 — Define core RFC, compatibility/deprecation/migration rules.
- [x] F08.2.T03 — Enforce privileged-runtime/CI conditions for trusted vs untrusted plugins.
- [x] F08.2.T04 — Document secret, data-rights, budget and no-real-trade boundaries.
- [x] F08.2.T05 — Verify component and core-change review paths with simulated PRs.

**Acceptance:** Component PR passes contract CI; breaking changes require migration and maintainer review.

#### F08.3 — Independent reproduction pilot
**Status:** Done · **Depends on:** F08.1,F08.2,F07.1 · **Target:** `examples/contributor_pilot, evaluation`
**Owner:** Agent 2 · **PR/commit:** [#76](https://github.com/manthanthakker/Finthesis/pull/76) (merged c802e0e) · **Test evidence:** Actual simulated source-only contributor pilot: two fresh offline wheel installations, author SDK and reviewer actual MCP 1.30.0 stdio, CLI/dashboard discovery; exact component/source/plan/run/data/artifact hashes and 7 identical synthetic evaluation periods; frozen wheelhouse/source before and after; independent rerun report byte-identical, five targeted tests pass. Real unaffiliated contributor not involved; [Research CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52922561067); [Package CI passed](https://github.com/manthanthakker/Finthesis/actions/runs/52922561065).

- [x] F08.3.T01 — Select one independently contributed feature and fixed benchmark protocol.
- [x] F08.3.T02 — Validate manifests, data/model rights, hashes and baseline assumptions.
- [x] F08.3.T03 — Reproduce run in isolated local environment and verify matched results.
- [x] F08.3.T04 — Discover same component through SDK/CLI/MCP and research explorer.
- [x] F08.3.T05 — Record reproduction discrepancies and only qualify verified results.

**Acceptance:** One external component independently reproduces; results usable through SDK/CLI/MCP.

#### F08.4 — Public-ready benchmark catalog
**Status:** Blocked (formal release decision; implementation merged) · **Depends on:** F08.3 · **Target:** `docs, README, benchmark catalog`
**Owner:** Agent 1 · **PR/commit:** [#77](https://github.com/manthanthakker/Finthesis/pull/77) / `2c1ea655c087b581bd55a94f65a2f3d5553e9cdc` · **Test evidence:** Regenerated synthetic-only public benchmark cards: 16-period QQQ-like backtest, 3 held-out synthetic forecast origins, verified recorded 7-period simulated contributor pilot. Exact regeneration/test and tracked-source audit passed with manual historical output review still needed; existing commercial Finthesis name collision documented; no release, rename, PyPI publication, private data or investment performance claim in that feature PR. Separate owner release decision pending. [Research CI](https://github.com/manthanthakker/Finthesis/actions/runs/52924641205) and [offline package CI](https://github.com/manthanthakker/Finthesis/actions/runs/52924641150) passed after the isolated Git archive regression fix. Tracked checkout audit: 313 files, zero high-confidence findings, eight manual review flags; not a security/history/rights clearance.

- [x] F08.4.T01 — Audit name, licenses, rights and public migration options.
- [x] F08.4.T02 — Create frozen benchmark cards with baseline results, cohort, uncertainty and limitations.
- [x] F08.4.T03 — Review artifacts for private info, credentials, restricted data/weights and misleading claims.
- [x] F08.4.T04 — Prepare publication checklist, rollback/compatibility and contributor docs.
- [ ] F08.4.T05 — Obtain separate explicit owner approval before formal release or any subsequent rename (repository rename to Finthesis already authorized; formal release remains pending).

**Acceptance:** No private artifacts/credentials, no misleading profitability claims; owner separately approves release.


## 2. Definition of done for every feature

- Isolated code and test changes within authorized scope; one feature, one reviewable change.
- Documented public contracts and examples; no silent schema behavior change.
- Unit/contract tests plus one targeted integration check for the relevant user entry point.
- Reproduce offline with fixed seed where applicable; state actual test results, failures, and limitations.
- Data rights and defaults explicit. No future data, holdout leakage, unauthorized network/compute or live orders.
- Finthesis public contracts, cross-interface tests and historical regression guards remain green; no direct pushes to master, unrelated repository changes, or formal release outside approved feature scope.

## 3. Original implementation sequence (historical)

Start with **F00.1, F00.2 and F01.1**. Inventory pre-existing research dependencies and establish regression baselines, create the proposed component folder structure and minimal contracts, and present the baseline/contract tests for review. Then parallelize F01.2–F01.7, integrate in dependency order, and pause at M1 to validate the ecosystem before formalizing M2 core contracts and building the M3 engine. Every milestone has an explicit review gate. Update evidence and status here after each feature PR.
