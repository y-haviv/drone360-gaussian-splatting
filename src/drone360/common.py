"""Shared helpers for the drone360 pipeline: paths, an isolated environment for child processes, logging, running tools.

Everything the pipeline needs lives inside the repository folder (all git-ignored):
    env/            Python environment (created by scripts\\windows\\setup.bat, via a portable micromamba)
    tools/ffmpeg/   static ffmpeg + ffprobe build
    tools/colmap/   COLMAP Windows CUDA build
    cache/          pip / torch download caches
Nothing is installed system-wide and no global setting (PATH, registry) is changed:
the PATH below is only given to processes started by the pipeline.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]   # repository root
SRC = KIT / "src"
ENV = KIT / "env"
TOOLS = KIT / "tools"
CACHE = KIT / "cache"
STATE = KIT / "state"
IS_WIN = os.name == "nt"


def _first(paths):
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None


def ffmpeg_bin_dir() -> Path | None:
    base = TOOLS / "ffmpeg"
    if not base.exists():
        return None
    exe = "ffmpeg.exe" if IS_WIN else "ffmpeg"
    hits = sorted(base.rglob(exe))
    return hits[0].parent if hits else None


def colmap_dir() -> Path | None:
    base = TOOLS / "colmap"
    if not base.exists():
        return None
    name = "COLMAP.bat" if IS_WIN else "colmap"
    hits = sorted(base.rglob(name))
    return hits[0].parent if hits else None


def kit_env() -> dict:
    """Environment for child processes: local tools first on PATH, caches inside the repository."""
    env = dict(os.environ)
    extra = []
    if IS_WIN:
        extra += [ENV, ENV / "Library" / "bin", ENV / "Scripts"]
    else:
        extra += [ENV / "bin"]
    extra += [ffmpeg_bin_dir()]
    cd = colmap_dir()
    if cd:
        # Call colmap.exe directly (not COLMAP.bat: the .bat wrapper breaks arguments that contain spaces).
        # This does what COLMAP.bat does: lib\ on PATH for the DLLs, Qt plugins path.
        extra += [cd / "bin", cd / "lib"] if IS_WIN else [cd]
        if IS_WIN:
            env["QT_PLUGIN_PATH"] = str(cd / "lib" / "plugins")
    extra = [str(p) for p in extra if p]
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    env["PYTHONPATH"] = os.pathsep.join([str(SRC)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"          # ignore packages installed in the user's own Python
    env["TORCH_HOME"] = str(CACHE / "torch")
    env["PIP_CACHE_DIR"] = str(CACHE / "pip")
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"   # nerfstudio 1.1.5 checkpoints with torch >= 2.6
    env["TQDM_DISABLE"] = env.get("TQDM_DISABLE", "0")
    return env


def python_exe() -> str:
    """The repository's own Python (falls back to the running interpreter)."""
    p = ENV / ("python.exe" if IS_WIN else "bin/python")
    return str(p) if p.exists() else sys.executable


def which(name: str) -> str | None:
    return shutil.which(name, path=kit_env()["PATH"])


def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Log:
    """Prints to the console and appends to a log file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str = ""):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def run(cmd, log_file: Path, cwd: Path | None = None, check: bool = True, echo_tail: int = 25) -> tuple[int, float, str]:
    """Run a command, stream its output to log_file, return (returncode, seconds, last lines)."""
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = _resolve(cmd)
    t0 = time.time()
    with open(log_file, "a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== {now()}  cwd={cwd or os.getcwd()}\n$ {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=cwd, env=kit_env(), stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        f.write(f"===== exit {p.returncode} after {dt:.1f} s\n")
    tail = tail_text(log_file, echo_tail)
    if check and p.returncode != 0:
        raise StepError(f"command failed (exit {p.returncode}): {' '.join(cmd[:4])} ...\nlast lines of {log_file}:\n{tail}")
    return p.returncode, dt, tail


def _resolve(cmd) -> list[str]:
    """Resolve a bare program name with the local PATH (Windows CreateProcess ignores the child's PATH)."""
    cmd = [str(c) for c in cmd]
    if cmd and not os.path.dirname(cmd[0]):
        cmd[0] = which(cmd[0]) or cmd[0]
    return cmd


def capture(cmd, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(_resolve(cmd), cwd=cwd, env=kit_env(), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def tail_text(path: Path, n: int = 25) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    return "\n".join(lines[-n:])


class StepError(RuntimeError):
    pass


def ns(module: str, *args) -> list:
    """Command that runs a nerfstudio entry point with the repository's Python.

    Uses `python -c "from <module> import entrypoint; entrypoint()"` instead of the ns-*.exe
    launchers, because the launchers hard-code the Python path and break when the folder is moved."""
    return [python_exe(), "-c", f"from {module} import entrypoint; entrypoint()", *args]


def write_json(path: Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default
