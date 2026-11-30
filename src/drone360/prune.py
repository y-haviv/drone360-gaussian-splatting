"""Remove Gaussians that only one or two training images rely on (view-specific floaters).

For every training view the scene is rendered once with a per-Gaussian scalar 'colour' w = 1; the gradient
of the rendered image sum with respect to w is the Gaussian's total blending weight in that view (how many
pixels' worth it contributes). A Gaussian is supported by a view when its weight there is at least `rel`
of its largest weight in any view and at least `min_px` pixels. Gaussians supported by <= `max_views`
views are removed. The held-out PSNR is measured before and after, and the pruned model is written as a
PLY in the same layout as `ns-export gaussian-splat`.

usage (Windows, from the repository):
    env\python.exe -m drone360.prune runs\<run> [--max-views 2]
then export the browser viewer from the pruned model:
    python -m drone360.web_export <run> --ply runs\<run>\export\splat_pruned.ply --standalone

On the garage model this removed 7.7% of the Gaussians with no change in held-out PSNR, but no visible change
in the floaters seen when walking off the flight path (see docs/experiments/2026-11-floaters.md).
"""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from gsplat import rasterization
from nerfstudio.utils.eval_utils import eval_setup

ap = argparse.ArgumentParser(description="Remove Gaussians that only a few training views rely on")
ap.add_argument("run", help="run folder (with outputs/ and export/)")
ap.add_argument("--max-views", type=int, default=2, help="remove Gaussians supported by at most this many views")
a = ap.parse_args()
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # nerfstudio 1.1.5 checkpoints with torch >= 2.6
run = Path(a.run).resolve(); MAXV = a.max_views
REL, MIN_PX, DOWN = 0.1, 0.5, 2
cfg = next((run / "outputs").rglob("config.yml")); os.chdir(run)
_, pipeline, _, _ = eval_setup(cfg, test_mode="test")
model = pipeline.model; gp = model.gauss_params
dev = gp["means"].device
cams = pipeline.datamanager.train_dataset.cameras.to(dev)
N = gp["means"].shape[0]

def metrics(tag):
    with torch.no_grad():
        m = pipeline.get_average_eval_image_metrics(output_path=None, get_std=False)
    m = {k: round(float(v), 4) for k, v in m.items() if k in ("psnr", "ssim", "lpips")}
    m["gaussians"] = int(gp["means"].shape[0]); print(tag, json.dumps(m), flush=True); return m

def view_weights(i, means, quats, scales, opac):
    c2w = cams.camera_to_worlds[i]
    R = c2w[:3, :3] * torch.tensor([1.0, -1.0, -1.0], device=dev)   # OpenGL -> OpenCV camera axes
    T = c2w[:3, 3:4]
    vm = torch.eye(4, device=dev); vm[:3, :3] = R.T; vm[:3, 3:4] = -R.T @ T
    K = torch.tensor([[cams.fx[i, 0] / DOWN, 0, cams.cx[i, 0] / DOWN],
                      [0, cams.fy[i, 0] / DOWN, cams.cy[i, 0] / DOWN], [0, 0, 1]], device=dev)
    W, H = int(cams.width[i, 0]) // DOWN, int(cams.height[i, 0]) // DOWN
    w = torch.ones(N, 1, device=dev, requires_grad=True)
    img, _, _ = rasterization(means, quats, scales, opac, w, vm[None], K[None], W, H, packed=False)
    img.sum().backward()
    return w.grad[:, 0]

before = metrics("before")
with torch.no_grad():
    means = gp["means"].detach(); quats = gp["quats"].detach()
    scales = torch.exp(gp["scales"].detach()); opac = torch.sigmoid(gp["opacities"].detach()).squeeze(-1)
n_views = cams.camera_to_worlds.shape[0]
t0 = time.time()
wmax = torch.zeros(N, device=dev)
for i in range(n_views):
    wmax = torch.maximum(wmax, view_weights(i, means, quats, scales, opac))
support = torch.zeros(N, device=dev)
for i in range(n_views):
    wi = view_weights(i, means, quats, scales, opac)
    support += ((wi >= REL * wmax) & (wi >= MIN_PX)).float()
print(f"weights from {n_views} views in {time.time() - t0:.0f} s", flush=True)
s = support.cpu().numpy()
hist = {str(k): int((s == k).sum()) for k in range(0, 6)}; hist[">5"] = int((s > 5).sum())
print("support histogram (views per Gaussian):", hist, flush=True)
keep = support > MAXV
orig = {k: v.data.clone() for k, v in gp.items()}
for k, v in orig.items():
    gp[k] = torch.nn.Parameter(v[keep].clone())
after = metrics(f"after removing {int((~keep).sum())} Gaussians supported by <= {MAXV} views")

# PLY in the ns-export layout
p = {k: v.detach().cpu().numpy() for k, v in gp.items()}
n = p["means"].shape[0]
fr = np.transpose(p["features_rest"], (0, 2, 1)).reshape(n, -1)       # channel-major like ns-export
cols = [("x", p["means"][:, 0]), ("y", p["means"][:, 1]), ("z", p["means"][:, 2]),
        ("nx", np.zeros(n)), ("ny", np.zeros(n)), ("nz", np.zeros(n))]
cols += [(f"f_dc_{i}", p["features_dc"][:, i]) for i in range(3)]
cols += [(f"f_rest_{i}", fr[:, i]) for i in range(fr.shape[1])]
cols += [("opacity", p["opacities"][:, 0])] + [(f"scale_{i}", p["scales"][:, i]) for i in range(3)]
cols += [(f"rot_{i}", p["quats"][:, i]) for i in range(4)]
data = np.stack([c for _, c in cols], 1).astype(np.float32)
hdr = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + "".join(f"property float {k}\n" for k, _ in cols) + "end_header\n"
out = run / "export" / "splat_pruned.ply"
out.write_bytes(hdr.encode() + data.tobytes())
(run / "prune_support.json").write_text(json.dumps({"max_views": MAXV, "rel": REL, "min_px": MIN_PX, "downscale": DOWN,
    "histogram": hist, "removed": int((~keep).sum()), "before": before, "after": after}, indent=1))
print("written", out, flush=True)
