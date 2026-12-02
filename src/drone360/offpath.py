"""Quality versus distance from the training cameras (for runs made with --eval-split leg).

    python -m drone360.offpath <run_name> [<run_name> ...]

For every held-out view: PSNR of the model render, and the distance from its camera to the nearest training
camera (in metres when the telemetry step gave a scale). Reports PSNR per distance band and writes
runs/<name>/figures/psnr_vs_distance.png and runs/<name>/offpath.json.
This measures what matters for free navigation: how fast quality drops when the viewer leaves the flight path.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

BANDS = [(0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 1e9)]   # metres; outdoors held-out views can be far


def per_view_psnr(renders: Path) -> list:
    from PIL import Image
    out = []
    for f in sorted(renders.glob("*.png")):
        im = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255
        w = im.shape[1] // 2
        mse = float(((im[:, :w] - im[:, w:2 * w]) ** 2).mean())
        out.append(10 * np.log10(1 / max(mse, 1e-10)))
    return out


def analyse(rd: Path) -> dict:
    t = json.loads((rd / "dataset" / "transforms.json").read_text(encoding="utf-8"))
    if "test_filenames" not in t:
        raise SystemExit(f"{rd.name}: not a --eval-split leg run")
    pos = {f["file_path"]: np.array(f["transform_matrix"], float)[:3, 3] for f in t["frames"]}
    train = np.array([pos[f] for f in t["train_filenames"] if f in pos])
    test_files = sorted(t["test_filenames"])          # nerfstudio keeps the dataset's (sorted) order
    steps = json.loads((rd / "state" / "steps.json").read_text(encoding="utf-8"))
    scale = steps.get("telemetry", {}).get("result", {}).get("scale_m_per_colmap_unit")
    if not scale:
        if "telemetry" not in steps and "report" not in steps:
            raise SystemExit(f"{rd.name}: the run has not reached the telemetry step yet; try again when it has finished")
        scale = 1.0                                   # no telemetry: distances in COLMAP units
    psnr = per_view_psnr(rd / "renders")
    if len(psnr) != len(test_files):
        raise SystemExit(f"{rd.name}: {len(psnr)} renders but {len(test_files)} test images")
    dist = np.array([np.linalg.norm(train - pos[f], axis=1).min() * scale for f in test_files])
    psnr = np.array(psnr)
    bands = []
    for lo, hi in BANDS:
        m = (dist >= lo) & (dist < hi)
        bands.append({"from_m": lo, "to_m": None if hi > 1e8 else hi, "views": int(m.sum()),
                      "psnr_mean": round(float(psnr[m].mean()), 2) if m.any() else None})
    res = {"views": len(psnr), "metres": scale != 1.0, "psnr_mean": round(float(psnr.mean()), 2),
           "psnr_within_1m": round(float(psnr[dist < 1].mean()), 2) if (dist < 1).any() else None,
           "bands": bands}
    (rd / "offpath.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(dist, psnr, s=10, alpha=0.6)
        ax.set_xlabel("distance to nearest training camera [m]")
        ax.set_ylabel("PSNR of held-out view [dB]")
        ax.set_title(f"{rd.name}: quality vs distance from the training path")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        (rd / "figures").mkdir(exist_ok=True)
        fig.savefig(rd / "figures" / "psnr_vs_distance.png", dpi=110)
        plt.close(fig)
    except ImportError:
        pass
    return res


def main(argv=None) -> int:
    names = argv if argv is not None else sys.argv[1:]
    if not names:
        print(__doc__)
        return 2
    for n in names:
        rd = Path(n)
        if not rd.exists():
            from drone360.common import KIT
            rd = KIT / "runs" / n
        r = analyse(rd)
        bands = "  ".join(f"{b['from_m']}-{b['to_m'] or '…'} m: {b['psnr_mean']} ({b['views']})" for b in r["bands"])
        print(f"{rd.name}: mean {r['psnr_mean']} dB | {bands}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
