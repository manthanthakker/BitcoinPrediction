"""Regenerate the synthetic-only benchmark cards from real offline workflows.

From the repository: PYTHONPATH=src python -m examples.benchmark_catalog.run
Add --check to compare against the frozen reference, or --output FILE to
write a different destination. No external data, credentials or model weights.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from examples.qqq_sma.run import run_reference
from finthesis import quickstart as qs
from finthesis.sdk import ArtifactRef, ResearchClient, ResearchSpec, InferPlan, EvaluatePlan
from finthesis.engine.training.materialize import ForecastOrigin

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "docs/finthesis/benchmark_catalog.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_digests():
    paths = sorted((ROOT / "src/finthesis").rglob("*.py"))
    paths += [ROOT / "examples/qqq_sma/run.py", Path(__file__)]
    # Paths are repository-relative; identity is independent of local location.
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def qqq_card(path):
    run_reference(path)
    report = json.loads((path / "comparison.json").read_text(encoding="utf-8"))
    arms = {
        name: {**{key: values["metrics"][key] for key in ("total_return", "max_drawdown", "costs")},
               "fill_count": values["fill_count"]}
        for name, values in report["arms"].items()
    }
    return {
        "id": "qqq-sma150-synthetic-v1", "workflow": "backtest",
        "command": "PYTHONPATH=src python -m examples.qqq_sma.run --output-dir NEW_DIRECTORY",
        "data_status": report["data_status"], "data_license": "MIT (generated fixture only)",
        "source_revision": report["source_revision"], "component_version": "0.1.0",
        "cohort": {"valuation_periods": report["valuation_periods"], "warmup_sessions": report["warmup_sessions"],
                   "partial_session_excluded": report["partial_session_excluded"]},
        "assumptions": {"initial_cash_usd": 10000, "sma_window": 150, "fee_bps": 10, "slippage_bps": 5,
                        "signal_execution": "next eligible synthetic open", "cash_yield": 0,
                        "corporate_actions": "none"},
        "baselines": ["Buy and hold", "Cash"], "results": arms,
        "evidence_sha256": report["hashes"], "experiment_fingerprint": report["experiment_fingerprint"],
        "uncertainty": {"status": "not_estimated", "reason": "16 illustrative correlated sessions; no statistical inference"},
        "limitations": ["Synthetic QQQ-like prices only; no authorized historical QQQ dataset was used.",
                        "This does not establish strategy profitability or market superiority.",
                        "Historical QQQ benchmark with licensed point-in-time data is not run."],
    }


def _payload(path, ref):
    file = path / "artifacts/content" / ref.kind / (ref.digest + ".json")
    if digest(file) != ref.digest:
        raise ValueError("Artifact digest mismatch")
    return json.loads(file.read_text(encoding="utf-8"))["payload"]


def forecast_card(path):
    actual = qs.run_forecast(path)
    checkpoint_ref = ArtifactRef(**actual["checkpoint_ref"])
    checkpoint = _payload(path, checkpoint_ref)
    mean_ref = ArtifactRef(**actual["metrics_ref"])
    mean_metrics = _payload(path, mean_ref)
    labels = ArtifactRef(**next(row for row in mean_metrics["sources"] if row["kind"] == "settled_labels"))
    task = qs.TaskPlan(qs.ref("task", "finthesis/log-return"), 1, "utc_day", "close")
    data = qs.DataPlan(qs.ref("dataset", "finthesis/synthetic-bars"),
                       qs.TimeRange(qs.day(0), qs.day(20)), (qs.ASSET,), ())
    cut = qs.day(20)
    client = ResearchClient.local(path, code_sha256=qs.source_identity(), evaluation_policy=qs.EvaluationPolicy(cut))
    # Run the inference-only baseline through the same SDK and evaluator.
    inference = client.plan(ResearchSpec(cut, "UTC", "utc_daily", 42, qs.BUDGET,
                                         InferPlan(data, task, qs.ref("model", "finthesis/persistence"), "offline")))
    policy = qs.ForecastPolicy(tuple(ForecastOrigin(qs.day(i), qs.day(i)) for i in (15, 16, 17)), "utc_daily")
    frozen = client.bind_forecast(inference, "root", qs.SyntheticBars(), policy)
    predicted = qs._require(client.submit(inference, {"dataset:root.bind-data": frozen}))
    prediction_ref = qs._output(predicted, "predictions")
    evaluation = client.plan(ResearchSpec(cut, "UTC", "utc_daily", 42, qs.BUDGET,
                             EvaluatePlan((qs.ref("evaluator", "reference/return-errors"),), "forecast",
                                          prediction_ref.digest, labels.digest, task)))
    scored = qs._require(client.submit(evaluation, {
        f"external:predictions:{prediction_ref.digest}": prediction_ref,
        f"external:settled_labels:{labels.digest}": labels,
    }))
    persistence_ref = qs._output(scored, "metrics")
    persistence = _payload(path, persistence_ref)
    if mean_metrics["cohort"] != persistence["cohort"]:
        raise ValueError("Comparison cohort mismatch")
    if mean_metrics["policy"] != persistence["policy"]:
        raise ValueError("Evaluation policy mismatch")
    return {
        "id": "forecast-log-return-synthetic-v1", "workflow": "train-infer-evaluate",
        "command": "PYTHONPATH=src python -m examples.benchmark_catalog.run",
        "data_status": "synthetic_only", "data_license": "MIT (generated fixture only)",
        "component_version": "0.1.0",
        "cohort": {"count": len(mean_metrics["cohort"]), "rows": mean_metrics["cohort"]},
        "assumptions": {"seed": 42, "task": mean_metrics["task"], "fit_cutoff": checkpoint["fit_cutoff"],
                        "split": "chronological training, validation, calibration and held-out; fixed test origins",
                        "budget": actual["declared_budget"], "evaluation_policy": mean_metrics["policy"]},
        "baselines": ["finthesis/persistence", "finthesis/historical-mean"],
        "results": {model: {row["name"]: row["value"] for row in values["metrics"]}
                    for model, values in (("finthesis/persistence", persistence),
                                          ("finthesis/historical-mean", mean_metrics))},
        "evidence_sha256": {"mean_metrics": mean_ref.digest, "persistence_metrics": persistence_ref.digest,
                            "settled_labels": labels.digest, "checkpoint": checkpoint_ref.digest,
                            "training_spec": checkpoint["spec_sha256"], "training_plan": checkpoint["plan_sha256"],
                            "training_cohort": checkpoint["training_cohort_sha256"],
                            "persistence_predictions": prediction_ref.digest,
                            "mean_predictions": next(row["digest"] for row in mean_metrics["sources"]
                                                     if row["kind"] == "predictions")},
        "uncertainty": {"status": "not_estimated", "reason": "3 held-out origins below evaluation policy minimum of 20"},
        "limitations": ["Generated monotonic BTC-like fixture, not actual BTC prices.",
                        "HistoricalMean is a statistical baseline, not a trained LLM or Chronos model.",
                        "Neither forecast accuracy on financial markets nor investment performance is established."],
    }


def pilot_card():
    # The recorded pilot is generated by the independent wheel/MCP runner,
    # not by this dependency-free catalog builder. Reference its hash instead
    # of silently repeating or implying a fresh independent run.
    report_path = ROOT / "examples/contributor_pilot/reproduction_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    author, reviewer = report["author"], report["reviewer"]
    evidence = author["evidence"]
    if (report["schema_version"] != 1 or not report["qualified"] or report["discrepancies"]
            or author["transport"] != "sdk" or reviewer["transport"] != "mcp-stdio"
            or evidence != reviewer["evidence"]):
        raise ValueError("Pilot report did not qualify for catalog evidence")
    arms = {m["stage"]: m for m in evidence["metrics"]}
    mapping = {"technical/sma": "arm-000.portfolio-metrics", "pilot/window-mean": "arm-001.portfolio-metrics"}
    if len(arms) != len(mapping) or set(arms) != set(mapping.values()):
        raise ValueError("Unexpected pilot comparison arms")
    baseline, candidate = (arms[stage] for stage in mapping.values())
    if baseline["cohort"] != candidate["cohort"]:
        raise ValueError("Pilot cohort mismatch")
    return {
        "id": "contributor-pilot-synthetic-v1", "workflow": "recorded-clean-wheel-sdk-mcp-reproduction",
        "command": "python examples/contributor_pilot/run.py FINTHESIS_WHEEL --mcp-wheelhouse PRESTAGED_WHEELHOUSE",
        "data_status": "synthetic_only", "data_license": "MIT (generated fixture only)",
        "component_version": "0.1.0", "cohort": {"count": baseline["cohort"], "matched": True},
        "assumptions": {"window": 3, "author_transport": author["transport"],
                        "reviewer_transport": reviewer["transport"], "discrepancies": []},
        "baselines": ["technical/sma"],
        "results": {name: {key: arms[stage]["values"][key] for key in ("total_return", "max_drawdown", "costs", "turnover")}
                    for name, stage in mapping.items()},
        "evidence_sha256": {"recorded_report": digest(report_path), "spec": evidence["spec_sha256"],
                            "plan": evidence["plan_sha256"], "code": evidence["code_sha256"],
                            "comparison": evidence["comparison_sha256"],
                            "baseline_metrics": baseline["digest"], "candidate_metrics": candidate["digest"]},
        "recorded_report": report_path.relative_to(ROOT).as_posix(),
        "uncertainty": {"status": "not_estimated", "reason": "7 illustrative correlated periods; parity check only"},
        "limitations": ["Recorded qualifying reproduction on the pilot's frozen wheel; regeneration of this catalog does not re-run it.",
                        "The contributor is simulated, not an independently recruited unaffiliated external author.",
                        "Synthetic parity demonstrates integration and repeatability, not improved performance or real-market returns."],
    }


def build_catalog():
    with TemporaryDirectory(prefix="synthetic-catalog-") as tmp:
        path = Path(tmp)
        cards = [qqq_card(path / "qqq"), forecast_card(path / "forecast"), pilot_card()]
    return {"schema_version": 1, "status": "pre-release_synthetic_only",
            "purpose": "Software behavior, not a financial performance leaderboard",
            "reference_python": ".".join(map(str, sys.version_info[:3])),
            "reproduction_note": "Exact artifact hashes include runtime identity; use the reference Python for exact checks. Numeric/cohort tests tolerate tiny floating-point variation across supported Python versions.",
            "source_sha256": source_digests(), "cards": cards}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    rendered = json.dumps(build_catalog(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.check:
        if args.output.read_text(encoding="utf-8") != rendered:
            print("Frozen catalog differs from this environment; inspect changes before refreshing.", file=sys.stderr)
            return 1
    else:
        args.output.write_text(rendered, encoding="utf-8")
    print(f"Synthetic benchmark catalog {'matches' if args.check else 'written'}: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
