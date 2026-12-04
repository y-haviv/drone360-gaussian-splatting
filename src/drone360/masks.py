"""Optional image masks: parts of every 360 frame to ignore (the person carrying the camera, the drone body,
people walking by).

If a run folder has a `masks/` folder with one equirectangular mask per frame (same file name as in `frames/`,
white = keep, black = ignore), the pipeline
  1. fills the masked pixels of the frames with grey before SfM, so COLMAP finds no features there,
  2. projects the masks into the same perspective crops as the images (dataset/masks/) and lists them in
     transforms.json, so splatfacto's loss ignores those pixels,
  3. reports a masked PSNR in the evaluation (only the kept pixels count).
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

GREY = 128
MARK = ".masked"


def _mask_for(masks_dir: Path, frame: Path) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        p = masks_dir / (frame.stem + ext)
        if p.exists():
            return p
    return None


def load_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Boolean keep-mask (True = keep), optionally resized to size=(width, height)."""
    from PIL import Image
    im = Image.open(path).convert("L")
    if size and im.size != size:
        im = im.resize(size, Image.NEAREST)
    return np.asarray(im) > 127


def apply_to_frames(rd: Path) -> int:
    """Grey out the masked pixels of rd/frames/* (once). Returns the number of frames masked."""
    from PIL import Image
    frames, masks = rd / "frames", rd / "masks"
    if (frames / MARK).exists():
        return int((frames / MARK).read_text() or 0)
    n = 0
    for f in sorted(frames.glob("*.jpg")):
        m = _mask_for(masks, f)
        if m is None:
            continue
        im = np.asarray(Image.open(f).convert("RGB")).copy()
        keep = load_mask(m, (im.shape[1], im.shape[0]))
        im[~keep] = GREY
        Image.fromarray(im).save(f, quality=95)
        n += 1
    (frames / MARK).write_text(str(n))
    return n


def assign_mask_paths(transforms: dict, crop_masks: list[str]) -> int:
    """Give every frame of transforms.json the mask of the same crop. Crop number k (frame_00001.jpg = 1) is the
    k-th crop in nerfstudio's sorted order, so crop_masks[k - 1] is its mask (a path relative to dataset/)."""
    n = 0
    for fr in transforms["frames"]:
        k = int(re.search(r"(\d+)", Path(fr["file_path"]).stem).group(1))
        if 1 <= k <= len(crop_masks):
            fr["mask_path"] = crop_masks[k - 1]
            n += 1
    return n


def crop_masks(rd: Path, crops: int) -> int:
    """Project rd/masks into perspective crops exactly like nerfstudio projects the frames (same function and size),
    save them as dataset/masks/frame_XXXXX.png and list them in transforms.json. Needs nerfstudio (GPU)."""
    from nerfstudio.process_data import equirect_utils
    from PIL import Image
    frames, masks, ds = rd / "frames", rd / "masks", rd / "dataset"
    tmp = rd / "masks_equirect_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for f in sorted(frames.glob("*.jpg")):           # same names and sizes as the frames nerfstudio projected
        m = _mask_for(masks, f)
        size = Image.open(f).size
        keep = load_mask(m, size) if m else np.ones(size[::-1], bool)
        Image.fromarray((keep * 255).astype(np.uint8)).convert("RGB").save(tmp / f.name, quality=100)
    pers = equirect_utils.compute_resolution_from_equirect(frames, crops)
    out = equirect_utils.generate_planar_projections_from_equirectangular(tmp, pers, crops)
    files = sorted(p for p in out.iterdir() if p.suffix.lower() == ".jpg")
    (ds / "masks").mkdir(exist_ok=True)
    rel = []
    for k, p in enumerate(files, start=1):
        keep = load_mask(p)
        name = f"masks/frame_{k:05d}.png"
        Image.fromarray((keep * 255).astype(np.uint8)).save(ds / name)
        rel.append(name)
    t = json.loads((ds / "transforms.json").read_text(encoding="utf-8"))
    n = assign_mask_paths(t, rel)
    (ds / "transforms.json").write_text(json.dumps(t, indent=4), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    return n


def fraction_test_files(files: list, train_fraction: float = 0.9) -> list:
    """Held-out files of nerfstudio's default 'fraction' split (evenly spaced train indices, the rest is test)."""
    n = len(files)
    train = set(np.linspace(0, n - 1, math.ceil(n * train_fraction), dtype=int).tolist())
    return [f for i, f in enumerate(files) if i not in train]


def masked_psnr(renders: Path, transforms: dict) -> dict | None:
    """Mean PSNR over the kept pixels of the held-out views (renders are real|render side by side, in the order of
    the sorted test file names)."""
    from PIL import Image
    by_file = {f["file_path"]: f.get("mask_path") for f in transforms["frames"]}
    if "test_filenames" in transforms:
        tests = sorted(transforms["test_filenames"])
    else:
        tests = fraction_test_files(sorted(by_file))
    files = sorted(renders.glob("*.png")) + sorted(renders.glob("*.jpg"))
    if len(files) != len(tests) or not any(by_file.get(t) for t in tests):
        return None
    base = renders.parent / "dataset"
    vals = []
    for f, t in zip(files, tests):
        im = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255
        w = im.shape[1] // 2
        keep = load_mask(base / by_file[t], (w, im.shape[0])) if by_file.get(t) else np.ones(im.shape[:2], bool)
        if keep.sum() < 100:
            continue
        mse = float(((im[:, :w] - im[:, w:2 * w])[keep] ** 2).mean())
        vals.append(10 * np.log10(1 / max(mse, 1e-10)))
    return {"psnr_masked": round(float(np.mean(vals)), 4), "views_masked": len(vals)} if vals else None
