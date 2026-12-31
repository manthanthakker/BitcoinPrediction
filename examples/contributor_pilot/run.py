"""Run the synthetic reproduction pilot in two fresh, isolated wheel installs.

Build the project wheel separately. Optionally stage the complete pinned MCP
SDK dependency wheelhouse beforehand; the pilot itself never downloads.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import os
import subprocess
import sys


@dataclass(frozen=True)
class Discrepancy:
    field: str
    reason: str


def digest(data):
    return sha256(data).hexdigest()


def compare(author, reviewer):
    discrepancies = []
    required = {"run_id","spec_sha256","plan_sha256","code_sha256","inputs","datasets",
                "plugins","outputs","metrics","comparison_sha256"}
    for role, result in (("author",author),("reviewer",reviewer)):
        if set(result.get("evidence",{})) != required:
            discrepancies.append(Discrepancy(role,"Incomplete evidence fields"))
            continue
        for key in required:
            if not result["evidence"][key]:
                discrepancies.append(Discrepancy(f"{role}.{key}","Missing provenance"))
        if not result.get("descriptor_sha256"):
            discrepancies.append(Discrepancy(role,"Missing descriptor identity"))
        for row in result["evidence"]["datasets"]:
            if not all(row.get(key) for key in ("source_sha256","source_revision","snapshot_sha256","license")):
                discrepancies.append(Discrepancy(role,"Missing dataset provenance"))
    for key in sorted(required):
        if author.get("evidence",{}).get(key) != reviewer.get("evidence",{}).get(key):
            discrepancies.append(Discrepancy(key,"Author/reviewer exact evidence mismatch"))
    if author.get("descriptor_sha256") != reviewer.get("descriptor_sha256"):
        discrepancies.append(Discrepancy("descriptor_sha256","Descriptor mismatch"))
    for role,result in (("author",author),("reviewer",reviewer)):
        if not {"sdk","cli","dashboard"} <= set(result.get("discovery",[])):
            discrepancies.append(Discrepancy(role,"Required discovery missing"))
    if reviewer.get("transport") != "mcp-stdio" or "mcp" not in reviewer.get("discovery",[]):
        discrepancies.append(Discrepancy("mcp","Pinned actual MCP stdio unavailable; fallback is not MCP verification"))
    return discrepancies


def verify_frozen(files):
    for path, expected in files.items():
        if not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError(f"Frozen input changed: {path.name}")


def subprocess_environment():
    # Do not inherit provider credentials or Python import paths.
    return {key:value for key,value in os.environ.items() if key in
            ("PATH","SYSTEMROOT","WINDIR","TEMP","TMP","TMPDIR","LANG","LC_ALL")} | {
            "PYTHONNOUSERSITE":"1","PIP_NO_INDEX":"1","PIP_DISABLE_PIP_VERSION_CHECK":"1",
            "PIP_CONFIG_FILE":os.devnull}


def run(wheel, *, mcp_wheelhouse=None):
    wheel = Path(wheel).resolve()
    fixture = Path(__file__).resolve().parent
    originals = [wheel, fixture/"worker.py", fixture/"window_mean.py"]
    dependencies = sorted(Path(mcp_wheelhouse).resolve().glob("*.whl")) if mcp_wheelhouse else []
    if mcp_wheelhouse and (not dependencies or not any(p.name.startswith("mcp-1.30.0-") for p in dependencies)):
        raise ValueError("Expected a complete local wheelhouse including MCP 1.30.0")
    files = originals+dependencies
    if len({path.name for path in files}) != len(files):
        raise ValueError("Duplicate frozen file names")
    # Read each input once before starting either environment. Each copy derives
    # from the same immutable byte snapshot, not from previous role's outputs.
    snapshots = {path:path.read_bytes() for path in files}
    frozen = {path:digest(body) for path,body in snapshots.items()}
    discrepancies = []
    results = {}
    with TemporaryDirectory(prefix="finthesis-pilot-") as folder:
        for mode in ("author","reviewer"):
            try:
                verify_frozen(frozen)
                root = Path(folder)/mode
                root.mkdir()
                copied = {}
                for original,body in snapshots.items():
                    path = root/original.name
                    path.write_bytes(body)
                    copied[path] = frozen[original]
                verify_frozen(copied)
                env = subprocess_environment()
                def call(args):
                    return subprocess.run(args,cwd=root,env=env,check=True,capture_output=True,
                                          text=True,timeout=180).stdout
                call([sys.executable,"-I","-m","venv",str(root/"venv")])
                python = root/"venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
                verify_frozen(copied)
                call([str(python),"-I","-m","pip","install","--no-index","--no-deps",str(root/wheel.name)])
                if mode == "reviewer" and dependencies:
                    call([str(python),"-I","-m","pip","install","--no-index","--no-deps",
                          *(str(root/path.name) for path in dependencies)])
                    call([str(python),"-I","-m","pip","check"])
                verify_frozen(copied)
                stdout = call([str(python),"-I",str(root/"worker.py"),mode,str(root/"workspace")])
                verify_frozen(copied)
                verify_frozen(frozen)
                results[mode] = json.loads(stdout)
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                discrepancies.append(Discrepancy(mode,f"Isolated reproduction failed: {type(exc).__name__}"))
    if set(results)=={"author","reviewer"}:
        discrepancies.extend(compare(results["author"],results["reviewer"]))
    qualified = not discrepancies and set(results)=={"author","reviewer"}
    return {"schema_version":1,"qualified":qualified,
            "scope":"Simulated contributor; synthetic data only; no external authorship or market-accuracy claim",
            "frozen_inputs":{path.name:sha for path,sha in frozen.items()},
            "author":results.get("author"),"reviewer":results.get("reviewer"),
            "discrepancies":[asdict(item) for item in discrepancies]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel",type=Path)
    parser.add_argument("--mcp-wheelhouse",type=Path)
    args=parser.parse_args()
    result=run(args.wheel,mcp_wheelhouse=args.mcp_wheelhouse)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    return 0 if result["qualified"] else 1


if __name__=="__main__":
    raise SystemExit(main())
