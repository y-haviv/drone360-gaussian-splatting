"""Check that everything the pipeline needs works on this computer. Takes about a minute.

Usage:  scripts\\windows\\check.bat      (or: python -m drone360.check_env)
Writes: logs\\check_env.json and state\\colmap_gpu.json (used by the pipeline to pick GPU or CPU SIFT).
"""
from __future__ import annotations

import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

from drone360.common import KIT, STATE, capture, ffmpeg_bin_dir, colmap_dir, write_json, IS_WIN

results: list[dict] = []


def check(name: str):
    def deco(fn):
        def wrapper():
            t0 = time.time()
            try:
                detail = fn() or ""
                ok = True
            except Exception as e:  # noqa: BLE001
                detail = f"{type(e).__name__}: {e}"
                ok = False
                (KIT / "logs").mkdir(exist_ok=True)
                with open(KIT / "logs" / "check_env_errors.log", "a", encoding="utf-8") as f:
                    f.write(f"\n--- {name}\n{traceback.format_exc()}")
            results.append({"check": name, "ok": ok, "detail": str(detail)[:300], "seconds": round(time.time() - t0, 1)})
            print(f"  [{'OK  ' if ok else 'FAIL'}] {name}: {detail}", flush=True)
            return ok
        return wrapper
    return deco


@check("Install location")
def c_path():
    p = str(KIT)
    warn = []
    if " " in p:
        warn.append("path has spaces")
    if any(ord(ch) > 127 for ch in p):
        raise RuntimeError(f"path has non-English characters: {p}  -> move the folder to e.g. C:\\drone360")
    free = shutil.disk_usage(p).free / 1e9
    if free < 20:
        warn.append(f"only {free:.0f} GB free (a run needs ~10 GB)")
    return f"{p} | {free:.0f} GB free" + (f" | note: {', '.join(warn)}" if warn else "")


@check("NVIDIA driver")
def c_driver():
    r = capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if r.returncode != 0:
        raise RuntimeError("nvidia-smi not found or failed: NVIDIA driver not installed")
    line = r.stdout.strip().splitlines()[0]
    drv = float(line.split(",")[1].strip().split(".")[0])
    if drv < 570:
        raise RuntimeError(f"{line} | driver {drv:.0f} < 570, too old for CUDA 12.8 (update the NVIDIA driver)")
    return line


@check("PyTorch + CUDA")
def c_torch():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__}: CUDA not available")
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    archs = torch.cuda.get_arch_list()
    # CUDA binaries run on any GPU of the same major version with an equal or higher minor
    # (e.g. sm_86 code runs on an RTX 40xx = sm_89). sm_120 (RTX 50xx) needs a same-major build.
    same_major = [a for a in archs if a.startswith("sm_") and a[3:-1] == str(cap[0]) and int(a[-1]) <= cap[1]]
    if not same_major:
        raise RuntimeError(f"GPU arch {arch} not supported by this torch build {archs}")
    x = torch.randn(2048, 2048, device="cuda")
    (x @ x).sum().item()
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)} ({arch})"


@check("gsplat CUDA kernels (forward + backward)")
def c_gsplat():
    import torch
    import gsplat
    from gsplat import rasterization
    n = 2000
    dev = "cuda"
    means = (torch.randn(n, 3, device=dev) * 0.3 + torch.tensor([0.0, 0.0, 3.0], device=dev)).requires_grad_()
    quats = torch.randn(n, 4, device=dev)
    scales = torch.rand(n, 3, device=dev) * 0.05
    opac = torch.rand(n, device=dev)
    colors = torch.rand(n, 3, device=dev)
    viewmats = torch.eye(4, device=dev)[None]
    Ks = torch.tensor([[200.0, 0, 128], [0, 200.0, 128], [0, 0, 1]], device=dev)[None]
    img, alpha, _ = rasterization(means, quats, scales, opac, colors, viewmats, Ks, 256, 256)
    img.sum().backward()
    if means.grad is None or not torch.isfinite(means.grad).all():
        raise RuntimeError("backward pass produced no/invalid gradients")
    import gsplat.strategy.default as gsd
    if "reset_every == 0 & step > 0" in Path(gsd.__file__).read_text(encoding="utf-8"):
        raise RuntimeError("gsplat opacity-reset fix is missing (run setup.bat again)")
    return f"gsplat {gsplat.__version__} (opacity-reset fix applied), rendered 256x256, gradients OK"


@check("nerfstudio")
def c_ns():
    import nerfstudio  # noqa: F401
    from nerfstudio.models.splatfacto import SplatfactoModel  # noqa: F401
    from importlib.metadata import version
    import nerfstudio.process_data.colmap_utils as cu
    if "drone360 patch" not in Path(cu.__file__).read_text(encoding="utf-8"):
        raise RuntimeError("nerfstudio COLMAP-overlap fix is missing (run setup.bat again)")
    return f"nerfstudio {version('nerfstudio')} (COLMAP-overlap fix applied)"


@check("ffmpeg / ffprobe")
def c_ffmpeg():
    d = ffmpeg_bin_dir()
    if not d:
        raise RuntimeError("tools\\ffmpeg missing (run setup.bat)")
    r = capture(["ffmpeg", "-version"])
    r2 = capture(["ffprobe", "-version"])
    if r.returncode or r2.returncode:
        raise RuntimeError("ffmpeg/ffprobe do not run")
    return f"{r.stdout.splitlines()[0][:60]} ({d})"


@check("COLMAP")
def c_colmap():
    d = colmap_dir()
    if not d:
        raise RuntimeError("tools\\colmap missing (run setup.bat)")
    r = capture(["colmap", "-h"])
    if r.returncode not in (0, 1) or "COLMAP" not in (r.stdout + r.stderr):
        raise RuntimeError(f"colmap does not run: {(r.stdout + r.stderr)[-200:]}")
    first = (r.stdout + r.stderr).strip().splitlines()[0]
    return f"{first} ({d})"


@check("COLMAP GPU feature extraction")
def c_colmap_gpu():
    """Run SIFT on two small images with the GPU. If it fails (e.g. a GPU newer than the COLMAP build),
    the pipeline falls back to CPU SIFT automatically (slower, same result)."""
    import numpy as np
    from PIL import Image
    with tempfile.TemporaryDirectory(dir=KIT) as tmp:
        tmp = Path(tmp)
        (tmp / "img").mkdir()
        rng = np.random.default_rng(0)
        base = (rng.random((96, 96)) * 255).astype("uint8")
        big = np.kron(base, np.ones((5, 5), dtype="uint8"))
        Image.fromarray(big).save(tmp / "img" / "a.jpg")
        Image.fromarray(np.roll(big, 15, axis=1)).save(tmp / "img" / "b.jpg")
        r = capture(["colmap", "feature_extractor", "--database_path", "db.db", "--image_path", "img",
                     "--SiftExtraction.use_gpu", "1"], cwd=tmp)
        ok = r.returncode == 0 and "Elapsed time" in (r.stdout + r.stderr)
        write_json(STATE / "colmap_gpu.json", {"use_gpu": ok, "checked": time.ctime()})
        if not ok:
            raise RuntimeError("GPU SIFT failed -> the pipeline will use CPU SIFT (slower). "
                               + (r.stdout + r.stderr).strip()[-150:].replace("\n", " "))
    return "GPU SIFT works"


def main() -> int:
    print(f"drone360 environment check  ({platform.platform()}, Python {platform.python_version()})")
    print(f"Folder: {KIT}\n")
    for fn in (c_path, c_driver, c_torch, c_gsplat, c_ns, c_ffmpeg, c_colmap, c_colmap_gpu):
        fn()
    hard_fail = [r for r in results if not r["ok"] and r["check"] != "COLMAP GPU feature extraction"]
    write_json(KIT / "logs" / "check_env.json", {"time": time.ctime(), "results": results})
    print()
    if hard_fail:
        print(f"RESULT: NOT READY - {len(hard_fail)} problem(s). Details: logs\\check_env_errors.log")
        return 1
    soft = [r for r in results if not r["ok"]]
    print("RESULT: READY" + (" (COLMAP will use CPU SIFT)" if soft else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
