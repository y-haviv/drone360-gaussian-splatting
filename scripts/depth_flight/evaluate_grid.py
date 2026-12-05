"""Compare Depth Anything V2 with a geometric reference: per-pixel ray casting into the collision map (solid voxels).
The splatfacto 'depth' output turned out too noisy to be a reference (floaters, see ex.png).
usage: python evaluate_grid.py <views dir> <collision web dir> <repo src> [step=4]"""
import json, sys, math
from pathlib import Path
import numpy as np
d = Path(sys.argv[1]); cw = Path(sys.argv[2]); sys.path.insert(0, sys.argv[3]); step = int(sys.argv[4]) if len(sys.argv) > 4 else 4
K = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0   # one fixed scale for the metric model (camera field of view)
from drone360 import collision
V = json.load(open(d / "views.json"))
cm = json.load(open(cw / "path.json"))["collision"]
grid = collision.decode(open(cw / "occ.bin", "rb").read(), cm); go = np.array(cm["origin"]); gv = cm["voxel"]
W, H, fx = V["width"], V["height"], V["fx"]
us, vs = np.meshgrid(np.arange(step / 2, W, step), np.arange(step / 2, H, step))
xc, yc = (us - W / 2) / fx, -(vs - H / 2) / fx                  # camera: x right, y up, looking along +forward
s = np.arange(gv / 2, 30, gv / 2)
def grid_depth(v):
    f, r, u = (np.array(v[k]) for k in ("forward", "right", "up"))
    dirs = f[None, None] + xc[..., None] * r + yc[..., None] * u                       # z = 1 rays
    norm = np.linalg.norm(dirs, axis=-1, keepdims=True); dn = dirs / norm
    out = np.full(xc.shape, np.nan)
    p0 = np.array(v["pos_m"])
    for i in range(xc.shape[0]):
        pts = p0 + dn[i][:, None, :] * s[None, :, None]
        idx = np.floor((pts - go) / gv).astype(int); ok = ((idx >= 0) & (idx < grid.shape)).all(-1)
        hit = np.zeros(ok.shape, bool); hit[ok] = grid[tuple(idx[ok].T)]
        dist = np.where(hit.any(1), s[hit.argmax(1)], np.nan)
        out[i] = dist / norm[i, :, 0]                                  # ray distance -> z-depth
    return out
rows = []
cy = slice(int(xc.shape[0] * 0.35), int(xc.shape[0] * 0.65)); cx = slice(int(xc.shape[1] * 0.35), int(xc.shape[1] * 0.65))
for v in V["views"]:
    n = v["name"]
    gt = grid_depth(v)
    rel = np.load(d / f"{n}_rel.npy").astype(np.float32)[step // 2::step, step // 2::step][:gt.shape[0], :gt.shape[1]]
    met = np.load(d / f"{n}_met.npy").astype(np.float32)[step // 2::step, step // 2::step][:gt.shape[0], :gt.shape[1]]
    spl = np.load(d / f"{n}_depth.npy").astype(np.float32)[step // 2::step, step // 2::step][:gt.shape[0], :gt.shape[1]]
    m = np.isfinite(gt) & (gt > 0.2)
    if m.sum() < 200:
        continue
    A = np.stack([rel[m], np.ones(m.sum())], 1); a, b = np.linalg.lstsq(A, 1 / gt[m], rcond=None)[0]
    rel_d = 1 / np.clip(a * rel + b, 1e-3, None)
    def sc(p):
        q = np.maximum(p[m] / gt[m], gt[m] / np.maximum(p[m], 1e-3)); return float((np.abs(p[m] - gt[m]) / gt[m]).mean()), float((q < 1.25).mean())
    row = dict(name=n, off=v["offset_m"])
    for k, p in (("rel", rel_d), ("met", met), ("metK", met * K), ("splat", spl)):
        row["ar_" + k], row["d1_" + k] = sc(p)
    row["scale_met"] = float(np.median(gt[m] / met[m]))
    wm = m[cy, cx]
    row["ahead_gt"] = float(np.percentile(gt[cy, cx][wm], 5)) if wm.sum() > 20 else np.nan
    row["ahead_met"] = float(np.percentile(met[cy, cx] * K, 5)); row["ahead_splat"] = float(np.nanpercentile(spl[cy, cx], 5))
    rows.append(row)
json.dump(rows, open(d / "depth_eval_grid.json", "w"))
print("views:", len(rows))
for off in sorted({r["off"] for r in rows}):
    R = [r for r in rows if r["off"] == off]; g = lambda k: float(np.nanmedian([r[k] for r in R]))
    gtn = np.array([r["ahead_gt"] < 2.0 for r in R]); mn = np.array([r["ahead_met"] < 2.0 for r in R])
    tp = (gtn & mn).sum()
    print(f"offset {off:g} m ({len(R)}): d1 / AbsRel  relative(aligned) {g('d1_rel'):.2f}/{g('ar_rel'):.2f}  metric {g('d1_met'):.2f}/{g('ar_met'):.2f}"
          f" (scale x{g('scale_met'):.2f}) metric x{K} {g('d1_metK'):.2f}/{g('ar_metK'):.2f}  splat-own {g('d1_splat'):.2f}/{g('ar_splat'):.2f} | ahead: |met-gt| {np.nanmedian([abs(r['ahead_met']-r['ahead_gt']) for r in R]):.2f} m,"
          f" |splat-gt| {np.nanmedian([abs(r['ahead_splat']-r['ahead_gt']) for r in R]):.2f} m; obstacle<2m gt {gtn.sum()} met {mn.sum()} both {tp}")
