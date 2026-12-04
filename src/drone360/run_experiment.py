"""360 video -> 3D Gaussian Splatting model, in one command, with a timing report.

Usage (from the repository folder):
    scripts\\windows\\run.bat  <stitched_360_video.mp4>  <run_name>  [options]
    scripts\\windows\\run.bat  D:\\flights\\campus_pano.mp4  campus  --osv D:\\flights\\DJI_0001_D.OSV
    (the .mp4 is exported from DJI Studio on the laptop first, see docs/drone360/dji-studio-export.md)

Steps (each is skipped if it already finished, so a stopped run continues where it stopped):
    1 frames     ffmpeg: one equirectangular frame every --every seconds of the video
    2 sfm        nerfstudio + COLMAP: 8 perspective crops per frame, camera poses
    3 train      nerfstudio splatfacto (gsplat), no web viewer (faster)
    4 eval       PSNR / SSIM / LPIPS on held-out images + real-vs-render figure
    5 export     Gaussian splat .ply (opens in SuperSplat)
    6 telemetry  (only with --osv) per-frame drone telemetry from the DJI file + comparison with COLMAP
    7 report     report.md / report.json with times, hardware, versions, results

Output: runs\\<run_name>\\   (report.md is the summary)
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import platform
import shlex
import shutil
import sys
import time
from pathlib import Path

from drone360.common import (KIT, STATE, Log, StepError, capture, ns, python_exe, read_json,
                    run, which, write_json)

STEPS = ["frames", "sfm", "train", "eval", "export", "telemetry", "report"]


# ---------------------------------------------------------------- helpers
def video_duration(video: Path) -> float:
    r = capture(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video])
    try:
        return float(r.stdout.strip().split()[0].rstrip(","))
    except (ValueError, IndexError):
        raise StepError(f"ffprobe could not read the video duration of {video}:\n{r.stderr[-300:]}")


def config_path(run_dir: Path) -> Path:
    hits = sorted((run_dir / "outputs").glob("*/splatfacto/*/config.yml"))
    if not hits:
        raise StepError("no trained model found (outputs/*/splatfacto/*/config.yml)")
    return hits[-1]


def gpu_info() -> dict:
    code = ("import torch,json;print(json.dumps({'gpu':torch.cuda.get_device_name(0),"
            "'torch':torch.__version__,'cuda':torch.version.cuda}))")
    r = capture([python_exe(), "-c", code])
    try:
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        info = {}
    r = capture(["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"])
    if r.returncode == 0 and r.stdout.strip():
        drv, mem = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        info.update(driver=drv, gpu_memory=mem)
    for pkg in ("nerfstudio", "gsplat"):
        r = capture([python_exe(), "-c", f"from importlib.metadata import version;print(version('{pkg}'))"])
        info[pkg] = r.stdout.strip() or "?"
    info["os"] = platform.platform()
    info["cpu"] = platform.processor()
    return info


# ---------------------------------------------------------------- steps
def extract_frames(a, rd: Path, log: Log, every: float | None = None) -> dict:
    out = rd / "frames"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    video = a.video
    dur = video_duration(video)
    # Default: a frame every --every seconds (1.8 s, as in the garage test), so a longer flight gets more
    # frames and the overlap between neighbouring frames stays the same. --frames N overrides this.
    every = every or a.every
    n_target = a.frames if a.frames else max(10, round(dur / every))
    fps = n_target / dur
    log(f"video {dur:.1f} s -> {n_target} frames, one every {1 / fps:.2f} s (fps={fps:.5f})")
    run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", f"fps={fps:.6f}", "-q:v", "2",
         out / "frame_%04d.jpg"], rd / "logs" / "1_frames.log")
    n = len(list(out.glob("*.jpg")))
    if n == 0:
        raise StepError("ffmpeg produced no frames")
    return {"frames": n, "video_seconds": round(dur, 2), "frames_fps": fps}


def step_frames(a, rd: Path, log: Log) -> dict:
    return extract_frames(a, rd, log)


def sfm_once(a, rd: Path, log: Log) -> dict:
    """nerfstudio + COLMAP on rd/frames -> rd/dataset. Returns the registration result (no quality guard)."""
    gpu = (read_json(STATE / "colmap_gpu.json", {}) or {}).get("use_gpu", True)
    attempts = [gpu, False] if gpu else [False]
    last_err = None
    for use_gpu in attempts:
        ds = rd / "dataset"
        if ds.exists():
            shutil.rmtree(ds)
        log(f"COLMAP feature extraction/matching on {'GPU' if use_gpu else 'CPU'}")
        cmd = ns("nerfstudio.scripts.process_data", "images", "--data", "frames", "--output-dir", "dataset",
                 "--camera-type", "equirectangular", "--images-per-equirect", str(a.crops),
                 "--matching-method", "sequential")
        if not use_gpu:
            cmd.append("--no-gpu")
        try:
            run(cmd, rd / "logs" / "2_sfm.log", cwd=rd)
        except StepError as e:
            last_err = e
            log("COLMAP on GPU failed, retrying on CPU" if use_gpu else "COLMAP failed")
            continue
        models = use_largest_model(rd, cmd, log)
        tj = rd / "dataset" / "transforms.json"
        if not tj.exists():
            last_err = StepError("COLMAP finished but transforms.json is missing (no reconstruction)")
            continue
        n_img = len(list((rd / "dataset" / "images").glob("*")))
        n_reg = len(json.loads(tj.read_text(encoding="utf-8"))["frames"])
        pct = round(100 * n_reg / max(n_img, 1), 2)
        log(f"COLMAP registered {n_reg}/{n_img} images ({pct}%), models {models}")
        return {"images": n_img, "registered": n_reg, "registration_pct": pct,
                "colmap_device": "GPU" if use_gpu else "CPU", "colmap_models": models}
    raise last_err or StepError("SfM failed")


def step_sfm(a, rd: Path, log: Log) -> dict:
    # Sequential matching: match each crop with the crops of the next --match-frames 360 frames (see setup patch)
    os.environ["DRONE360_SEQ_OVERLAP"] = str(a.crops * a.match_frames)
    log(f"COLMAP sequential matching overlap: {a.crops * a.match_frames} images ({a.match_frames} frames ahead)")
    use_masks = (rd / "masks").is_dir()
    if use_masks:
        from drone360 import masks
        log(f"masks: {masks.apply_to_frames(rd)} frames greyed where masked (no retry with re-extracted frames)")
        a.no_retry = True
    try:
        res = sfm_once(a, rd, log)
    except StepError as e:
        res, first_err = None, e
    # COLMAP's incremental mapper is sensitive to which frames it gets: on the garage clip, frames every 1.78 s
    # gave 97.5% registered, every 1.80 s only 61-66% (the model split in two), every 1.2 s 96%.
    # So if too few images register, try once more automatically with denser frames and keep the better result.
    if (res is None or res["registration_pct"] < RETRY_BELOW_PCT) and not a.frames and not a.no_retry:
        dense = round(a.every * 2 / 3, 2)
        log(f"only {res['registration_pct'] if res else 0}% registered: retrying once with denser frames "
            f"(every {dense} s instead of {a.every} s)")
        for d in ("frames", "dataset"):
            old = rd / f"{d}_try1"
            if old.exists():
                shutil.rmtree(old)
            if (rd / d).exists():
                shutil.move(str(rd / d), str(old))
        fr2 = extract_frames(a, rd, log, every=dense)
        try:
            res2 = sfm_once(a, rd, log)
        except StepError:
            res2 = None
        if res2 and (res is None or res2["registration_pct"] > res["registration_pct"]):
            log(f"denser frames are better: {res2['registration_pct']}% (kept)")
            res2.update({"retry": f"denser frames every {dense} s", "first_try_pct": res["registration_pct"] if res else 0,
                         "frames": fr2["frames"], "frames_fps": fr2["frames_fps"]})
            for d in ("frames", "dataset"):
                shutil.rmtree(rd / f"{d}_try1", ignore_errors=True)
            res = res2
        else:
            log("denser frames were not better: keeping the first result")
            for d in ("frames", "dataset"):
                if (rd / f"{d}_try1").exists():
                    shutil.rmtree(rd / d, ignore_errors=True)
                    shutil.move(str(rd / f"{d}_try1"), str(rd / d))
            if res:
                res["retry"] = f"denser frames every {dense} s tried, {res2['registration_pct'] if res2 else 0}%, not used"
    if res is None:
        raise first_err
    if res["registration_pct"] < MIN_REGISTERED_PCT:
        # Do not spend 30 min training on a broken reconstruction.
        raise StepError(f"COLMAP registered only {res['registered']}/{res['images']} images ({res['registration_pct']}%), "
                        f"below {MIN_REGISTERED_PCT}%. Models found: {res['colmap_models']}. Check the video "
                        f"(blur, coverage), or try --every 1.0.")
    if use_masks:
        res["masked_crops"] = masks.crop_masks(rd, a.crops)
        log(f"masks: {res['masked_crops']} crops get a mask in transforms.json")
    return res


RETRY_BELOW_PCT = 90
MIN_REGISTERED_PCT = 50


def _n_images(model_dir: Path) -> int:
    f = model_dir / "images.bin"
    try:
        with open(f, "rb") as fh:
            return struct.unpack("<Q", fh.read(8))[0]
    except (OSError, struct.error):
        return 0


def use_largest_model(rd: Path, cmd: list, log: Log) -> dict:
    """COLMAP may split the scene into several models (sparse/0, sparse/1, ...) and the first one is not
    always the largest (seen with COLMAP 3.9.1: sparse/0 = 3 images, sparse/1 = 624 images).
    nerfstudio always uses sparse/0, so if a bigger model exists we swap it into sparse/0 and let
    nerfstudio rebuild transforms.json from it (--skip-colmap --skip-image-processing: images are already there)."""
    sp = rd / "dataset" / "colmap" / "sparse"
    if not sp.exists():
        return {}
    models = {d.name: _n_images(d) for d in sorted(sp.iterdir()) if d.is_dir()}
    if not models:
        return models
    best = max(models, key=models.get)
    if best == "0" or models[best] <= models.get("0", 0):
        return models
    log(f"COLMAP produced several models {models}; using the largest (sparse/{best}) instead of sparse/0")
    shutil.move(str(sp / "0"), str(sp / f"small_{'0'}"))
    shutil.move(str(sp / best), str(sp / "0"))
    # nerfstudio refined the intrinsics only on the small model; do the same step on the chosen one
    run(["colmap", "bundle_adjuster", "--input_path", sp / "0", "--output_path", sp / "0",
         "--BundleAdjustment.refine_principal_point", "1"], rd / "logs" / "2_sfm.log", cwd=rd)
    run(cmd + ["--skip-colmap", "--skip-image-processing"], rd / "logs" / "2_sfm.log", cwd=rd)
    return models


def step_train(a, rd: Path, log: Log) -> dict:
    out = rd / "outputs"
    if out.exists():
        shutil.rmtree(out)
    if a.live:
        log(f"training splatfacto, {a.iters} iterations, LIVE VIEWER ON: open http://localhost:7007 in Chrome "
            f"(training is ~20% slower; do not use --live for timing runs)")
    else:
        log(f"training splatfacto, {a.iters} iterations, viewer off")
    split = apply_eval_split(rd / "dataset" / "transforms.json", a.eval_split, a.crops)
    log(f"evaluation split: {split}")
    extra = shlex.split(a.ns_args) if a.ns_args else []
    if extra:
        log(f"extra training options: {' '.join(extra)}")
    run(ns("nerfstudio.scripts.train", a.method, "--data", "dataset", "--output-dir", "outputs",
           "--experiment-name", "model", "--timestamp", "run", "--max-num-iterations", str(a.iters),
           "--pipeline.datamanager.cache-images", a.cache_images,
           "--pipeline.datamanager.cache-images-type", "uint8",
           "--vis", "viewer" if a.live else "tensorboard",
           "--viewer.quit-on-train-completion", "True", *extra,
           "nerfstudio-data", "--downscale-factor", str(a.downscale)), rd / "logs" / "3_train.log", cwd=rd)
    cfg = config_path(rd)
    return {"iterations": a.iters, "method": a.method, "ns_args": a.ns_args, "downscale": a.downscale,
            "eval_split": split, "config": str(cfg.relative_to(rd)), "live_viewer": bool(a.live)}


def apply_eval_split(transforms: Path, mode: str, crops: int) -> dict:
    """Write the train/test image lists into transforms.json (nerfstudio reads them when present).

    fraction: remove any lists -> nerfstudio's default (90% train, evenly spaced test images).
    leg:      all crops of the 360 frames in the first half of the flight -> train, second half -> test.
    gap:      all crops of the 360 frames in the middle 20% of the flight -> test, the rest -> train: a stretch of
              the path the model never saw, with seen positions on both sides of it.
    custom:   frames listed in <run>/state/split.json, {"test": [...], "drop": [...]} (0-based 360-frame indices
              in flight order): "test" frames are held out, "drop" frames are used neither for training nor for
              testing (e.g. to train on one pass of a multi-pass flight and test on another).
    """
    import re
    t = json.loads(transforms.read_text(encoding="utf-8"))
    for k in ("train_filenames", "val_filenames", "test_filenames"):
        t.pop(k, None)
    if mode in ("leg", "gap", "custom"):
        def frame_of(fp):
            return (int(re.search(r"(\d+)", Path(fp).stem).group(1)) - 1) // crops
        frames = sorted({frame_of(f["file_path"]) for f in t["frames"]})
        drop = set()
        if mode == "leg":
            held = set(frames[len(frames) // 2:])
        elif mode == "custom":
            spec = json.loads((transforms.parent.parent / "state" / "split.json").read_text(encoding="utf-8"))
            held, drop = set(spec.get("test", [])), set(spec.get("drop", [])) - set(spec.get("test", []))
        else:
            lo = round(len(frames) * 0.4)
            held = set(frames[lo:lo + max(1, round(len(frames) * 0.2))])
        train = [f["file_path"] for f in t["frames"] if frame_of(f["file_path"]) not in held | drop]
        test = [f["file_path"] for f in t["frames"] if frame_of(f["file_path"]) in held]
        t["train_filenames"], t["val_filenames"], t["test_filenames"] = train, test, test
    transforms.write_text(json.dumps(t, indent=4), encoding="utf-8")
    if mode in ("leg", "gap", "custom"):
        return {"mode": mode, "train_images": len(train), "test_images": len(test)}
    return {"mode": "fraction"}


def step_eval(a, rd: Path, log: Log) -> dict:
    cfg = config_path(rd)
    renders = rd / "renders"
    if renders.exists():
        shutil.rmtree(renders)
    run(ns("nerfstudio.scripts.eval", "--load-config", cfg.relative_to(rd), "--output-path", "eval.json",
           "--render-output-path", "renders"), rd / "logs" / "4_eval.log", cwd=rd)
    res = json.loads((rd / "eval.json").read_text(encoding="utf-8"))["results"]
    out = {k: round(float(res[k]), 4) for k in ("psnr", "ssim", "lpips", "fps") if k in res}
    out.update(comparison_figure(renders, rd / "figures" / "eval_comparison.jpg"))
    t = json.loads((rd / "dataset" / "transforms.json").read_text(encoding="utf-8"))
    if any("mask_path" in f for f in t["frames"]):
        from drone360 import masks
        out.update(masks.masked_psnr(renders, t) or {})
    return out


def comparison_figure(renders: Path, out_path: Path) -> dict:
    """Per-view PSNR from nerfstudio's real|render images, and a best/median/worst figure."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    files = sorted(renders.glob("*.png")) + sorted(renders.glob("*.jpg"))
    scores = []
    for f in files:
        im = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255
        w = im.shape[1] // 2
        mse = float(((im[:, :w] - im[:, w:2 * w]) ** 2).mean())
        scores.append((10 * np.log10(1 / max(mse, 1e-10)), f))
    if not scores:
        return {}
    scores.sort()
    picks = [("Best view", scores[-1]), ("Median view", scores[len(scores) // 2]), ("Worst view", scores[0])]
    W = 1280
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    tiles = []
    head = Image.new("RGB", (W, 50), (30, 30, 30))
    d = ImageDraw.Draw(head)
    d.text((W // 4 - 120, 10), "Real image (held out)", fill="white", font=font)
    d.text((3 * W // 4 - 120, 10), "Model render", fill="white", font=font)
    tiles.append(head)
    for label, (p, f) in picks:
        im = Image.open(f).convert("RGB")
        im = im.resize((W, int(W * im.height / im.width)))
        bar = Image.new("RGB", (W, 40), (60, 60, 60))
        ImageDraw.Draw(bar).text((12, 6), f"{label}  (PSNR {p:.1f} dB)", fill="white", font=font)
        tiles += [bar, im]
    canvas = Image.new("RGB", (W, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        canvas.paste(t, (0, y))
        y += t.height
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return {"views": len(scores), "psnr_worst": round(scores[0][0], 2),
            "psnr_median": round(scores[len(scores) // 2][0], 2), "psnr_best": round(scores[-1][0], 2)}


def step_export(a, rd: Path, log: Log) -> dict:
    cfg = config_path(rd)
    run(ns("nerfstudio.scripts.exporter", "gaussian-splat", "--load-config", cfg.relative_to(rd),
           "--output-dir", "export"), rd / "logs" / "5_export.log", cwd=rd)
    ply = rd / "export" / "splat.ply"
    if not ply.exists():
        raise StepError("export finished but export/splat.ply is missing")
    n = 0
    with open(ply, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.startswith(b"end_header"):
                break
    return {"gaussians": n, "ply_mb": round(ply.stat().st_size / 1e6, 1)}


def step_telemetry(a, rd: Path, log: Log) -> dict:
    if not a.osv:
        log("no --osv given: telemetry step skipped")
        return {"skipped": True}
    from drone360 import telemetry as T
    csv_path = rd / "telemetry" / "frame_metadata.csv"
    summ = T.extract_telemetry_multi(a.osv, csv_path, rd / "telemetry" / "work")
    log(f"telemetry: {summ}")
    T.telemetry_figure(csv_path, rd / "figures" / "telemetry.png")
    st = read_json(rd / "state" / "steps.json", {}) or {}
    fps = st.get("sfm", {}).get("result", {}).get("frames_fps") or st.get("frames", {}).get("result", {}).get("frames_fps")
    cmp = T.compare(rd / "dataset" / "transforms.json", csv_path, fps, a.crops, rd / "figures" / "colmap_vs_telemetry.png")
    log(f"COLMAP vs telemetry: RMS {cmp['rms_m']} m (horizontal {cmp['rms_horizontal_m']} m, "
        f"vertical {cmp['rms_vertical_m']} m), scale {cmp['scale_m_per_colmap_unit']} m/unit")
    return {**summ, **cmp}


def step_report(a, rd: Path, log: Log) -> dict:
    st = read_json(rd / "state" / "steps.json", {}) or {}
    info = read_json(rd / "state" / "hardware.json", {}) or {}
    R = {k: v.get("result", {}) for k, v in st.items()}
    T = {k: v.get("seconds", 0) for k, v in st.items() if k != "report"}

    def mm(s):
        return f"{int(s // 60)} min {int(s % 60):02d} s" if s >= 60 else f"{s:.0f} s"

    rows = [("1. Frames (ffmpeg)", "frames", f"{R.get('sfm', {}).get('frames') or R.get('frames', {}).get('frames', '?')} frames"
             + (f" (after retry: {R['sfm']['retry']})" if R.get("sfm", {}).get("retry") else "")),
            ("2. Camera poses (COLMAP)", "sfm",
             f"{R.get('sfm', {}).get('registered', '?')}/{R.get('sfm', {}).get('images', '?')} images "
             f"({R.get('sfm', {}).get('registration_pct', '?')}%), {R.get('sfm', {}).get('colmap_device', '')}"),
            ("3. Training (splatfacto)", "train", f"{R.get('train', {}).get('iterations', '?')} iterations"),
            ("4. Evaluation", "eval", f"PSNR {R.get('eval', {}).get('psnr', '?')}, SSIM {R.get('eval', {}).get('ssim', '?')}, "
                                      f"LPIPS {R.get('eval', {}).get('lpips', '?')}"),
            ("5. Export (.ply)", "export", f"{R.get('export', {}).get('gaussians', '?')} Gaussians, "
                                          f"{R.get('export', {}).get('ply_mb', '?')} MB"),
            ("6. Telemetry", "telemetry", "skipped" if R.get("telemetry", {}).get("skipped") else
             f"RMS {R.get('telemetry', {}).get('rms_m', '?')} m vs COLMAP "
             f"(horizontal {R.get('telemetry', {}).get('rms_horizontal_m', '?')} m, "
             f"vertical {R.get('telemetry', {}).get('rms_vertical_m', '?')} m), scale "
             f"{R.get('telemetry', {}).get('scale_m_per_colmap_unit', '?')} m/unit")]
    total = sum(T.values())
    md = [f"# Run report: {a.name}", "",
          f"Video: `{Path(a.video).name}`" + (f"  ·  DJI file(s): " + ", ".join(f"`{Path(o).name}`" for o in a.osv) if a.osv else ""),
          f"Settings: {R.get('sfm', {}).get('frames') or R.get('frames', {}).get('frames', '?')} frames, {a.crops} crops per frame, {a.iters} training iterations", "",
          "## Hardware", "",
          f"GPU **{info.get('gpu', '?')}** ({info.get('gpu_memory', '?')}), driver {info.get('driver', '?')}  ",
          f"torch {info.get('torch', '?')} (CUDA {info.get('cuda', '?')}), nerfstudio {info.get('nerfstudio', '?')}, "
          f"gsplat {info.get('gsplat', '?')}  ", f"{info.get('os', '')}", "",
          "## Steps", "", "| Step | Time | Result |", "|---|---|---|"]
    md += [f"| {label} | {mm(T.get(key, 0))} | {res} |" for label, key, res in rows]
    md += [f"| **Total** | **{mm(total)}** | |", ""]
    ev = R.get("eval", {})
    if ev:
        md += ["## Quality", "",
               f"Held-out views: {ev.get('views', '?')}; per-view PSNR worst {ev.get('psnr_worst')} / "
               f"median {ev.get('psnr_median')} / best {ev.get('psnr_best')} dB. Figure: `figures/eval_comparison.jpg`.", ""]
    md += ["## Files", "", "- `export/splat.ply` – the model (drag into https://superspl.at/editor)",
           "- `figures/` – comparison and telemetry figures", "- `logs/` – full output of every step",
           f"- view the model: `scripts\\windows\\view.bat {a.name}`", ""]
    (rd / "report.md").write_text("\n".join(md), encoding="utf-8")
    write_json(rd / "report.json", {"run": a.name, "settings": vars(a), "hardware": info, "seconds": T,
                                    "total_seconds": total, "results": R})
    return {"total_seconds": round(total, 1)}


FUNCS = {"frames": step_frames, "sfm": step_sfm, "train": step_train, "eval": step_eval,
         "export": step_export, "telemetry": step_telemetry, "report": step_report}


# ---------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser(description="360 video -> Gaussian Splatting model, with timings.")
    p.add_argument("video", help="stitched equirectangular 360 video (.mp4 exported from DJI Studio)")
    p.add_argument("name", help="run name (output folder runs\\<name>)")
    p.add_argument("--osv", nargs="+", default=None,
                   help="the drone's original .OSV file(s) for per-frame telemetry (optional). A flight saved as "
                        "several files: give all of them, in order (as they were placed on the DJI Studio timeline)")
    p.add_argument("--every", type=float, default=1.8,
                   help="take one 360 frame every N seconds of video (default 1.8 s)")
    p.add_argument("--frames", type=int, default=None,
                   help="fixed number of 360 frames instead of --every (e.g. 80)")
    p.add_argument("--crops", type=int, default=8, choices=[8, 14], help="perspective crops per 360 frame")
    p.add_argument("--match-frames", type=int, default=4,
                   help="COLMAP matches each 360 frame with the next N frames (default 4; nerfstudio's own default "
                        "is about 1, which split the model on the garage test)")
    p.add_argument("--iters", type=int, default=30000, help="training iterations (default 30000)")
    p.add_argument("--cache-images", default="cpu", choices=["cpu", "gpu"],
                   help="keep training images in RAM (cpu, safe) or GPU memory (gpu, a bit faster, needs VRAM)")
    p.add_argument("--method", default="splatfacto", choices=["splatfacto", "splatfacto-big"],
                   help="nerfstudio Gaussian Splatting configuration (default splatfacto)")
    p.add_argument("--ns-args", default="",
                   help="extra nerfstudio training options in one quoted string, e.g. "
                        "\"--pipeline.model.use-bilateral-grid True\"")
    p.add_argument("--downscale", type=int, default=1,
                   help="train on images downscaled by this factor (default 1 = full crop resolution; "
                        "nerfstudio's automatic choice would halve crops larger than 1600 px)")
    p.add_argument("--eval-split", default="fraction", choices=["fraction", "leg", "gap", "custom"],
                   help="held-out images: 'fraction' = every 10th image along the path (default); "
                        "'leg' = train on the first half of the flight and test on the second half, i.e. on "
                        "positions and directions the model never saw (for out-and-back flights); "
                        "'gap' = test on the middle 20%% of the flight, train on the rest (a stretch the model "
                        "never saw, with seen positions on both sides); 'custom' = the frames listed in "
                        "runs\\<name>\\state\\split.json ({\"test\": [...], \"drop\": [...]}, 0-based frame indices)")
    p.add_argument("--no-retry", action="store_true",
                   help="do not retry SfM with denser frames when fewer than 90%% of the images register")
    p.add_argument("--live", action="store_true",
                   help="watch the model while it trains in the web viewer (http://localhost:7007); ~20%% slower")
    p.add_argument("--from-step", choices=STEPS, default=None, help="re-run from this step on")
    p.add_argument("--only", choices=STEPS, default=None, help="run only this step")
    a = p.parse_args()
    a.video = str(Path(a.video).resolve())
    if a.osv:
        a.osv = [str(Path(o).resolve()) for o in a.osv]
    if Path(a.video).suffix.lower() == ".osv":
        print("The first argument must be the stitched 360 video (.mp4) exported from DJI Studio, not the .OSV.\n"
              "Stitch it first on the laptop (see docs/drone360/dji-studio-export.md), then give the .OSV with --osv for the telemetry.")
        return 2
    for o in a.osv or []:
        if Path(o).suffix.lower() != ".osv" or not Path(o).exists():
            print(f"--osv must be the drone's original .OSV file(s) and must exist: {o}")
            return 2
    if not Path(a.video).exists():
        print(f"video not found: {a.video}")
        return 2

    rd = KIT / "runs" / a.name
    (rd / "logs").mkdir(parents=True, exist_ok=True)
    log = Log(rd / "logs" / "pipeline.log")
    state_file = rd / "state" / "steps.json"
    state = read_json(state_file, {}) or {}
    prev = read_json(rd / "state" / "settings.json")
    settings = {k: getattr(a, k) for k in ("video", "osv", "every", "frames", "crops", "match_frames", "iters", "cache_images",
                                       "method", "ns_args", "downscale", "eval_split")}
    if prev and prev != settings and not a.from_step and not a.only:
        log("settings changed since the last run of this name -> starting over (use a new name to keep both)")
        state = {}
    write_json(rd / "state" / "settings.json", settings)

    if a.from_step:
        for s in STEPS[STEPS.index(a.from_step):]:
            state.pop(s, None)
    todo = [a.only] if a.only else STEPS
    if a.only:
        state.pop(a.only, None)

    log(f"run '{a.name}' in {rd}")
    if not (rd / "state" / "hardware.json").exists() or "frames" not in state:
        write_json(rd / "state" / "hardware.json", gpu_info())
    hw = read_json(rd / "state" / "hardware.json", {})
    log(f"GPU: {hw.get('gpu', '?')} | torch {hw.get('torch', '?')} | nerfstudio {hw.get('nerfstudio', '?')} | gsplat {hw.get('gsplat', '?')}")

    for s in todo:
        if s in state and s != "report":
            log(f"step {s}: already done ({state[s]['seconds']:.0f} s), skipping")
            continue
        log(f"step {s}: start")
        t0 = time.time()
        try:
            res = FUNCS[s](a, rd, log)
        except StepError as e:
            log(f"step {s}: FAILED\n{e}")
            log(f"Fix the problem and run the same command again: finished steps are kept.")
            return 1
        dt = time.time() - t0
        state[s] = {"seconds": round(dt, 1), "result": res, "finished": time.ctime()}
        write_json(state_file, state)
        log(f"step {s}: done in {dt:.0f} s  {json.dumps(res, ensure_ascii=False)[:200]}")

    log(f"finished. Summary: {rd / 'report.md'}")
    print("\n" + (rd / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
