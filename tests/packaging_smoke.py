"""Install a built wheel in a clean venv and run from outside the checkout.

Run: python tests/packaging_smoke.py path/to/finthesis_research-*.whl
Requires no external services or runtime dependencies. The supplied wheel is
already built; installation uses no index and never resolves dependencies.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys
import time
import venv
import zipfile


def _run(command,cwd,env):
    completed=subprocess.run([str(value) for value in command],cwd=cwd,env=env,
                             text=True,capture_output=True,timeout=120,check=False)
    if completed.returncode:
        raise RuntimeError(f"Offline wheel smoke failed ({completed.returncode}): {completed.stderr[:2000]}")
    return completed.stdout


def verify_wheel(wheel):
    wheel=Path(wheel).resolve(strict=True)
    with zipfile.ZipFile(wheel) as archive:
        names=archive.namelist()
        assert any(name=="finthesis/quickstart.py" for name in names)
        assert any(name.endswith(".dist-info/licenses/LICENSE") for name in names)
        assert all(name.startswith(("finthesis/","finthesis_research-")) for name in names),names
        assert not any(name.endswith((".csv",".parquet",".safetensors",".pt",".pkl")) for name in names)
    with TemporaryDirectory(prefix="finthesis-wheel-smoke-") as folder:
        root=Path(folder)
        environment=root/"venv"
        venv.EnvBuilder(with_pip=True,system_site_packages=False).create(environment)
        scripts=environment/("Scripts" if os.name=="nt" else "bin")
        python=scripts/("python.exe" if os.name=="nt" else "python")
        starter=scripts/("finthesis-quickstart.exe" if os.name=="nt" else "finthesis-quickstart")
        cli=scripts/("finthesis.exe" if os.name=="nt" else "finthesis")
        dashboard=scripts/("finthesis-dashboard.exe" if os.name=="nt" else "finthesis-dashboard")
        cwd=root/"outside-checkout"
        cwd.mkdir()
        env={key:value for key,value in os.environ.items() if key not in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV")}
        env.update(PIP_NO_INDEX="1",PIP_DISABLE_PIP_VERSION_CHECK="1",PYTHONNOUSERSITE="1")
        _run([python,"-m","pip","install","--no-index","--no-deps",wheel],cwd,env)
        _run([python,"-m","pip","check"],cwd,env)
        import_check="""
import importlib.metadata as m, importlib.util as u, pathlib, sys
import finthesis
from finthesis.sdk import ResearchClient
assert pathlib.Path(finthesis.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve())
assert m.version('finthesis-research') == finthesis.__version__
assert not [r for r in (m.requires('finthesis-research') or []) if 'extra ==' not in r]
for name in ('torch','chronos','numpy','pandas','sklearn','mcp','tensorflow'):
    assert u.find_spec(name) is None, name
    assert name not in sys.modules, name
assert u.find_spec('btc_forecast') is None
print(finthesis.__version__)
"""
        _run([python,"-I","-c",import_check],cwd,env)
        evidence={}
        for workflow,count in (("backtest",7),("forecast",3)):
            start=time.monotonic()
            output=cwd/workflow
            raw=_run([starter,workflow,"--output-dir",output],cwd,env)
            report=json.loads(raw)
            assert report["cohort_count"]==count
            assert report["declared_budget"]["max_cost_cents"]==0
            assert not report["declared_budget"]["network"]
            assert "synthetic" in report["dataset"]
            assert report==json.loads((output/"summary.json").read_text())
            evidence[workflow]={"elapsed_seconds_including_startup":time.monotonic()-start,
                                "process_peak_rss_bytes":report["process_peak_rss_bytes_observed"],
                                "cohort_count":count,"metrics_digest":report["metrics_ref"]["digest"]}
        diag=json.loads(_run([dashboard,"--workspace",cwd/"backtest","--format","json"],cwd,env))
        assert diag["read_only"] and diag["selected"]["status"]=="verified_terminal"
        assert len(diag["selected"]["metrics"])==1 and not diag["row_disclosure"]
        evidence["dashboard"]={"installed_entrypoint":True,"run_id":diag["selected_run_id"],"read_only":True}
        # Console CLI uses the installed wheel and the same SDK; no source path.
        workspace=cwd/"cli-workspace"
        config=cwd/"demo.json"
        config.write_text(_run([cli,"--workspace",workspace,"prepare-demo"],cwd,env),encoding="utf-8")
        submitted=json.loads(_run([cli,"--workspace",workspace,"run",config],cwd,env))
        assert submitted["record"]["attempts"], submitted
        evidence["cli"]={"offline_demo_run_id":submitted["record"]["run_id"],"installed_entrypoint":True}
        return {"wheel":wheel.name,"wheel_bytes":wheel.stat().st_size,"fresh_venv":True,
                "runtime_dependency_count":0,"evidence":evidence}


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit(__doc__)
    print(json.dumps(verify_wheel(sys.argv[1]),indent=2,sort_keys=True))
