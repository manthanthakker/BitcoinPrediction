"""Targeted working-tree audit of tracked public files; never print matched values.

This is a preflight aid, not a full secret scanner, data-rights review, or
history audit. Review notebooks, historical reports and all candidate artifacts
manually before any formal release. Never run against a private research tree.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
_PATTERNS = {
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    "github_token": re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,})\b"),
    "aws_access_key": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "openai_token": re.compile(rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}\b"),
    "google_api_key": re.compile(rb"\bAIza[A-Za-z0-9_-]{35}\b"),
    "slack_token": re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{25,}\b"),
    "hf_token": re.compile(rb"\bhf_[A-Za-z0-9]{30,}\b"),
}
_WEIGHTS = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".h5", ".hdf5", ".gguf", ".pkl", ".pickle", ".joblib", ".bin"}
_DATA = {".csv", ".tsv", ".parquet", ".feather", ".sqlite", ".db", ".npy", ".npz"}
_ARCHIVE = {".zip", ".tar", ".gz", ".7z"}
_FIXTURES = {
    "tests/fixtures/synthetic_crypto_daily.csv",
    "tests/fixtures/synthetic_equity_actions.csv",
    "tests/fixtures/synthetic_equity_bars.csv",
    "tests/fixtures/synthetic_equity_calendar.csv",
}
_PRIVATE_PARTS = {".cache", ".market-data-cache", "private-research", "private-financial-genai", "artifacts", "credentials"}
_SOURCE_PREFIX = "src/finthesis/engine/artifacts/"


def audit_path(name, root):
    candidate = PurePosixPath(name)
    path = root / name
    kinds = set()
    manual = set()
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        kinds.add("not_regular_tracked_file")
        return sorted(kinds), sorted(manual)
    # Never examine linked targets, external files, ignored files or git history.
    if (candidate.name == ".env" or candidate.name.startswith(".env.")
            or candidate.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}):
        kinds.add("credential_file_path")
    if (any(p in _PRIVATE_PARTS or p.startswith("private-") for p in candidate.parts)
            and not name.startswith(_SOURCE_PREFIX)):
        kinds.add("private_or_generated_path")
    if candidate.suffix.lower() in _WEIGHTS:
        kinds.add("model_weight_or_checkpoint_path")
    if candidate.suffix.lower() in _DATA and name not in _FIXTURES:
        kinds.add("unreviewed_data_path")
    if candidate.suffix.lower() in _ARCHIVE:
        kinds.add("archive_path")
    if candidate.suffix.lower() in {".pdf", ".ipynb"}:
        manual.add("historical_report_or_notebook_review")
    # Avoid decompressing arbitrary binary artifacts; review these separately.
    body = path.read_bytes()
    if b"\x00" in body[:8192]:
        if candidate.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".svg"}:
            manual.add("binary_content_review")
    else:
        kinds.update(kind for kind, expression in _PATTERNS.items() if expression.search(body))
    return sorted(kinds), sorted(manual)


def audit(root=ROOT):
    root = Path(root).resolve()
    try:
        top = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], cwd=root, stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if Path(top).resolve() != root:
            raise RuntimeError("Audit requires the root of the intended Git checkout")
        output = subprocess.check_output(["git", "ls-files", "-z"], cwd=root, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Audit requires a readable Git checkout; archived source is not an audit target") from exc
    names = sorted(set(name.decode("utf-8", errors="surrogateescape") for name in output.split(b"\x00") if name))
    findings = []
    manual_review = []
    for name in names:
        kinds, manual = audit_path(name, root)
        if kinds:
            findings.append({"path": name, "categories": kinds})
        if manual:
            manual_review.append({"path": name, "categories": manual})
    return {"status": "findings_require_resolution" if findings else "no_high_confidence_findings",
            "tracked_file_count": len(names), "findings": findings, "manual_review": manual_review,
            "scope": "Tracked working-tree files only; not exhaustive or history-wide; no secret values emitted."}


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        findings = audit()
    except RuntimeError as exc:
        print(json.dumps({"status": "audit_unavailable", "reason": str(exc)}))
        return 2
    print(json.dumps(findings, indent=2, sort_keys=True))
    return int(bool(findings["findings"]))


if __name__ == "__main__":
    raise SystemExit(main())
