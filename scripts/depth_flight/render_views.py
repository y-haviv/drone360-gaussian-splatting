"""Render RGB + the model's own depth from a trained splatfacto model, at every 360-frame position of the flight
path (looking forward, level) and at the same positions shifted sideways (off the path, where the model blurs).

usage: python render_views.py <run dir> <out dir> [offsets_m=0,1,2] [res=512x384] [fov=90]
Writes <out>/<off>_<k>.png, <out>/<off>_<k>_depth.npy (z-depth in metres, float16), <out>/views.json (poses in
metres, the model's metres-per-unit)."""
import json, math, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

rd = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
offsets = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]
w, h = (int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "512x384").split("x"))
fov = float(sys.argv[5]) if len(sys.argv) > 5 else 90.0
meta = json.loads((rd / "web" / "path.json").read_text())
mpu = meta["metres_per_unit"]

import os
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # own nerfstudio 1.1.5 checkpoint, torch >= 2.6
os.chdir(rd)
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup
cfg = sorted(rd.glob("outputs/*/splatfacto/*/config.yml"))[-1]
_, pipeline, _, _ = eval_setup(cfg, test_mode="inference")
dp = pipeline.datamanager.dataparser
names, c2ws = [], []
for split in ("train", "test"):
    o = dp.get_dataparser_outputs(split=split)
    names += [Path(f).stem for f in o.image_filenames]
    c2ws.append(o.cameras.camera_to_worlds)
c2w = torch.cat(c2ws).numpy()
idx = np.array([int(n.split("_")[-1]) - 1 for n in names])
groups = {}
for i, k in enumerate(idx):
    groups.setdefault(k // 8, []).append(i)
order = sorted(groups)
pos = np.array([c2w[groups[g], :, 3].mean(0) for g in order])
up = c2w[:, :, 1].mean(0); up /= np.linalg.norm(up)
fwd = []
for i in range(len(pos)):
    d = pos[min(len(pos) - 1, i + 3)] - pos[max(0, i - 3)]
    d = d - up * d.dot(up); n = np.linalg.norm(d)
    fwd.append(d / n if n > 1e-9 else (fwd[-1] if fwd else np.cross(up, [1.0, 0, 0])))
fx = (w / 2) / math.tan(math.radians(fov) / 2)
views = []
model = pipeline.model
for off in offsets:
    for k, (p, f) in enumerate(zip(pos, fwd)):
        f = f / np.linalg.norm(f); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
        c = p + r * (off / mpu)                                   # shifted sideways by `off` metres
        pose = torch.tensor(np.stack([r, u, -f, c], 1)[None], dtype=torch.float32)
        cam = Cameras(fx=fx, fy=fx, cx=w / 2, cy=h / 2, width=w, height=h, camera_type=CameraType.PERSPECTIVE,
                      camera_to_worlds=pose).to(model.device)
        with torch.no_grad():
            o = model.get_outputs_for_camera(cam)
        rgb = (o["rgb"].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        depth = o["depth"][..., 0].cpu().numpy() * mpu
        acc = o["accumulation"][..., 0].cpu().numpy() if "accumulation" in o else np.ones_like(depth)
        name = f"{off:g}_{k:04d}"
        Image.fromarray(rgb).save(out / f"{name}.png")
        np.save(out / f"{name}_depth.npy", depth.astype(np.float16))
        np.save(out / f"{name}_acc.npy", acc.astype(np.float16))
        views.append({"name": name, "offset_m": off, "frame": int(order[k]), "pos_m": (c * mpu).tolist(),
                      "forward": f.tolist(), "right": r.tolist(), "up": u.tolist()})
    print(f"offset {off} m: {len(pos)} views", flush=True)
json.dump({"metres_per_unit": mpu, "width": w, "height": h, "fov_deg": fov, "fx": fx, "views": views},
          open(out / "views.json", "w"), indent=0)
print("done", len(views))
