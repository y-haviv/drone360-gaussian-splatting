"""Installs everything the drone360 pipeline needs INTO THE REPOSITORY FOLDER (called by scripts\\windows\\setup.bat).

Each part is skipped if it is already installed, so running setup.bat again continues where it stopped.
Nothing outside the repository folder is changed: no system PATH, no registry, no global Python packages.

Downloads (all official project sources except the gsplat build, see below):
    PyTorch 2.7.1 + CUDA 12.8      download.pytorch.org            ~3 GB
    gsplat 1.5.3 Windows build     github.com/nagadomi/gsplat-windows-builds (prebuilt, so nothing is compiled)
    nerfstudio 1.1.5 + its deps    pypi.org                        ~1 GB
    ffmpeg (static, essentials)    gyan.dev                        ~100 MB
    COLMAP 3.9.1 (Windows, CUDA)   github.com/colmap/colmap        ~80 MB
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from drone360.common import CACHE, KIT, TOOLS, Log, StepError, capture, kit_env, python_exe, run

LOGF = KIT / "logs" / "setup.log"
log = Log(LOGF)
PY = python_exe()
CONSTRAINTS = KIT / "requirements" / "drone360-constraints.txt"
PYTAG = f"cp{sys.version_info.major}{sys.version_info.minor}"

TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
GSPLAT_WHEEL = ("https://github.com/nagadomi/gsplat-windows-builds/releases/download/v20251230_6/"
                f"gsplat-1.5.3%2Bpt27cu128-{PYTAG}-{PYTAG}-win_amd64.whl")
FFMPEG_ZIP = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
COLMAP_ZIP = "https://github.com/colmap/colmap/releases/download/3.9.1/COLMAP-3.9.1-windows-cuda.zip"


def pip(*args):
    run([PY, "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", *args], LOGF)


def has(code: str) -> bool:
    return capture([PY, "-c", code]).returncode == 0


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "drone360-setup"})
    log(f"  downloading {url}")
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got, last = 0, time.time()
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if time.time() - last > 5:
                pct = f"{100 * got / total:.0f}%" if total else ""
                print(f"    {got / 1e6:.0f} MB {pct}", flush=True)
                last = time.time()
    tmp.replace(dest)
    return dest


def unzip(zip_path: Path, target: Path):
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target)


def part(title: str, done_check, action):
    print(f"\n== {title}", flush=True)
    if done_check():
        log(f"{title}: already installed")
        return
    t0 = time.time()
    action()
    if not done_check():
        raise StepError(f"{title}: installed, but the check still fails (see logs\\setup.log)")
    log(f"{title}: done in {time.time() - t0:.0f} s")



# gsplat 1.5.3, strategy/default.py:  `if step % self.reset_every == 0 & step > 0:`
# Python reads this as (step % reset_every == 0) and (0 > 0), i.e. always False, so the periodic opacity
# reset never runs. Result with nerfstudio splatfacto: ~2x more Gaussians, slower training and ~2 dB lower PSNR
# (measured on the garage data: 7k steps, PSNR 23.4 vs 25.2 with gsplat 1.4.0). Fixed in place:
GSPLAT_BUG = "if step % self.reset_every == 0 & step > 0:"
GSPLAT_FIX = "if step % self.reset_every == 0 and step > 0:  # drone360 patch: \"& step > 0\" disabled the opacity reset"


def _gsplat_default_py() -> Path:
    out = subprocess.run([PY, "-c", "import gsplat.strategy.default as m; print(m.__file__)"],
                         capture_output=True, text=True, env=kit_env())
    return Path(out.stdout.strip())


# nerfstudio 1.1.5 runs COLMAP's sequential matcher with its default overlap of 10 images. With 8 crops per 360
# frame that links each crop only to the next frame, so one weak link splits the model (garage, 79 frames: 66%
# registered). The patch lets the pipeline pass a larger overlap (DRONE360_SEQ_OVERLAP, set by run_experiment).
NS_ANCHOR = """    if matching_method == "vocab_tree":
        vocab_tree_filename = get_vocab_tree()"""
NS_PATCH = """    if matching_method == "sequential" and __import__("os").environ.get("DRONE360_SEQ_OVERLAP"):  # drone360 patch
        feature_matcher_cmd.append("--SequentialMatching.overlap " + __import__("os").environ["DRONE360_SEQ_OVERLAP"])
"""


def _ns_colmap_utils() -> Path:
    out = subprocess.run([PY, "-c", "import nerfstudio.process_data.colmap_utils as m; print(m.__file__)"],
                         capture_output=True, text=True, env=kit_env())
    return Path(out.stdout.strip())


def ns_patched() -> bool:
    try:
        return "drone360 patch" in _ns_colmap_utils().read_text(encoding="utf-8")
    except OSError:
        return False


def patch_ns():
    f = _ns_colmap_utils()
    raw = f.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    anchor = NS_ANCHOR.replace("\n", nl)
    if "drone360 patch" not in raw:
        if raw.count(anchor) != 1:
            raise StepError("nerfstudio colmap_utils.py has an unexpected layout; cannot apply the overlap patch")
        f.write_bytes(raw.replace(anchor, NS_PATCH.replace("\n", nl) + anchor).encode("utf-8"))


def gsplat_patched() -> bool:
    try:
        return GSPLAT_BUG not in _gsplat_default_py().read_text(encoding="utf-8")
    except OSError:
        return False


def patch_gsplat():
    f = _gsplat_default_py()
    s = f.read_text(encoding="utf-8")
    if GSPLAT_BUG in s:
        f.write_text(s.replace(GSPLAT_BUG, GSPLAT_FIX), encoding="utf-8")

def main() -> int:
    if sys.platform != "win32":
        print("This installer is for Windows. On Linux see README (section 'Linux').")
        return 1
    log(f"setup start, root = {KIT}, python = {PY}")
    try:
        part("1/6 PyTorch 2.7.1 (CUDA 12.8)",
             lambda: has("import torch,sys;sys.exit(0 if torch.__version__.startswith('2.7.1') and torch.version.cuda=='12.8' else 1)"),
             lambda: pip("torch==2.7.1", "torchvision==0.22.1", "--index-url", TORCH_INDEX))
        part("2/6 gsplat 1.5.3 (prebuilt CUDA kernels)",
             lambda: has("import gsplat,sys;sys.exit(0 if gsplat.__version__.startswith('1.5.3') else 1)"),
             lambda: pip(GSPLAT_WHEEL, "-c", CONSTRAINTS))
        part("2b gsplat fix: opacity reset (operator-precedence bug in gsplat 1.5.3)",
             gsplat_patched, patch_gsplat)
        part("3/6 nerfstudio 1.1.5",
             lambda: has("import nerfstudio.scripts.train, nerfstudio.models.splatfacto"),
             lambda: (pip("-r", KIT / "requirements" / "drone360-nerfstudio-deps.txt", "-c", CONSTRAINTS),
                      pip("nerfstudio==1.1.5", "--no-deps")))

        part("3b nerfstudio fix: larger COLMAP sequential-matching overlap", ns_patched, patch_ns)

        def get_ffmpeg():
            z = download(FFMPEG_ZIP, CACHE / "downloads" / "ffmpeg-release-essentials.zip")
            unzip(z, TOOLS / "ffmpeg")
        part("4/6 ffmpeg (static build)",
             lambda: bool(list((TOOLS / "ffmpeg").rglob("ffprobe.exe"))) if (TOOLS / "ffmpeg").exists() else False,
             get_ffmpeg)

        def get_colmap():
            z = download(COLMAP_ZIP, CACHE / "downloads" / "COLMAP-3.9.1-windows-cuda.zip")
            unzip(z, TOOLS / "colmap")
        part("5/6 COLMAP 3.9.1 (CUDA)",
             lambda: bool(list((TOOLS / "colmap").rglob("COLMAP.bat"))) if (TOOLS / "colmap").exists() else False,
             get_colmap)

        # LPIPS weights are downloaded on first evaluation; fetch them now so evaluation also works offline.
        part("6/6 evaluation model weights (LPIPS)",
             lambda: (CACHE / "torch" / "hub" / "checkpoints").exists() and any((CACHE / "torch" / "hub" / "checkpoints").iterdir()),
             lambda: run([PY, "-c", "from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L; L(normalize=True)"], LOGF))
    except StepError as e:
        log(f"SETUP FAILED: {e}")
        return 1
    except Exception as e:  # noqa: BLE001  (network errors etc.)
        log(f"SETUP FAILED: {type(e).__name__}: {e}")
        return 1

    print("\n== Checking the environment", flush=True)
    return subprocess.call([PY, "-m", "drone360.check_env"], env=kit_env())


if __name__ == "__main__":
    sys.exit(main())
