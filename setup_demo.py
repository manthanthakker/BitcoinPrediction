"""Start a local Finthesis synthetic research lab from a source checkout.

Default operation provisions a pip-free, dependency-free virtual environment.
Optional `--with-mcp` explicitly permits installing the reviewed MCP SDK.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
MCP_VERSION = "1.30.0"


def safe_directory(parent: Path, name: str) -> Path:
    """Create one real directory underneath a trusted root, refusing symlinks."""
    path = parent / name
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise RuntimeError(f"Unsafe demo directory: {name}")
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or path.resolve() != (parent.resolve() / name):
        raise RuntimeError(f"Unsafe demo directory: {name}")
    return path


def clean_env(root: Path) -> dict[str, str]:
    """Only forward OS/runtime necessities, never agent or market-data keys."""
    allowed = ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP",
               "TMPDIR", "LANG", "LC_ALL", "DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR")
    return {
        **{key: os.environ[key] for key in allowed if key in os.environ},
        "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_INPUT": "1",
        "PIP_CONFIG_FILE": os.devnull,
    }


def prepare(root: Path, *, with_mcp: bool, wheelhouse: Path | None) -> tuple[Path, Path, dict[str, str]]:
    cache = safe_directory(root, ".cache")
    lab = safe_directory(cache, "finthesis-demo")
    # Separate environments keep an opted-in dependency install out of the default lab.
    environment = safe_directory(lab, "venv-mcp" if with_mcp else "venv-base")
    executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.exists():
        if any(environment.iterdir()):
            raise RuntimeError("Incomplete demo environment; remove that directory manually and retry")
        venv.EnvBuilder(with_pip=False, symlinks=False).create(environment)
    if (not executable.is_file() or executable.is_symlink()
            or not executable.resolve().is_relative_to(environment.resolve())):
        raise RuntimeError("Unexpected demo interpreter")
    cfg = environment / "pyvenv.cfg"
    if cfg.is_symlink() or not cfg.is_file() or "include-system-site-packages = false" not in cfg.read_text(encoding="utf-8").lower():
        raise RuntimeError("Demo requires an isolated virtual environment")
    env = clean_env(root)
    if with_mcp:
        pip_ready = subprocess.run([str(executable), "-I", "-c", "import pip"], env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if pip_ready.returncode:
            subprocess.run([str(executable), "-I", "-m", "ensurepip", "--upgrade"],
                           env=env, check=True, timeout=60)
        # No installs on subsequent launches when the reviewed version is already present.
        check = subprocess.run([str(executable), "-I", "-c",
                                f"from importlib.metadata import version; assert version('mcp') == '{MCP_VERSION}'"],
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if check.returncode:
            command = [str(executable), "-I", "-m", "pip", "--isolated", "install",
                       "--disable-pip-version-check", "--no-input", "--only-binary=:all:", f"mcp=={MCP_VERSION}"]
            if wheelhouse:
                command += ["--no-index", "--find-links", str(wheelhouse)]
            print("Installing opted-in MCP SDK from " + ("local wheelhouse" if wheelhouse else "package index"), flush=True)
            subprocess.run(command, env=env, check=True, timeout=300)
        subprocess.run([str(executable), "-I", "-m", "pip", "--isolated", "check"],
                       env=env, check=True, timeout=30)
    return executable, lab, env


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="Loopback port; 0 chooses a free port")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
    parser.add_argument("--with-mcp", action="store_true",
                        help="Opt in to installing mcp==1.30.0 (network unless a wheelhouse is specified)")
    parser.add_argument("--wheelhouse", type=Path, help="Trusted, complete local MCP dependency wheelhouse")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port must be 0–65535")
    if args.wheelhouse and (not args.with_mcp or not args.wheelhouse.is_dir()):
        parser.error("--wheelhouse requires --with-mcp and an existing local directory")
    if sys.version_info < (3, 11):
        parser.error("Python 3.11+ is required")
    try:
        executable, lab, env = prepare(ROOT, with_mcp=args.with_mcp,
                                       wheelhouse=args.wheelhouse.resolve() if args.wheelhouse else None)
        command = [str(executable), "-m", "examples.local_demo.server", "--root", str(lab),
                   "--port", str(args.port)]
        if args.no_browser:
            command.append("--no-browser")
        if args.with_mcp:
            command.append("--enable-mcp")
        return subprocess.run(command, cwd=ROOT, env=env).returncode
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        print("Demo setup failed. Check Python, directory permissions and port, or use a complete MCP wheelhouse.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
