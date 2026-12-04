"""Export a trained run for the web viewer: a compact .splat file and the flight path.

    python -m drone360.web_export <run_name> [--metres-per-unit M] [--min-opacity 0.02]

Writes runs/<run_name>/web/: scene.splat, top.splat (overview without the ceiling), path.json and index.html (a browser viewer that opens on the
flight path, with first-person controls and a "fly the path" mode). Serve the folder over HTTP to view it:
scripts\\windows\\web.bat <run_name> does both.

.splat layout (32 bytes per Gaussian, the format used by common web 3DGS viewers):
    position float32 x3 | scale float32 x3 | colour RGBA uint8 x4 | rotation quaternion uint8 x4 (w,x,y,z)
Only the base colour (degree-0 spherical harmonics) is kept, so view-dependent effects are dropped;
this cuts the file to about 1/8 of the .ply.

Coordinates are those of the trained model; path.json gives the vertical direction. If the telemetry step ran, the scene is scaled to
metres with the telemetry scale, so that the viewer's walking speed is in m/s.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


def read_ply(path: Path) -> dict:
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("not a binary PLY file")
            header += line
        text = header.decode("ascii", "replace")
        if "binary_little_endian" not in text:
            raise ValueError("only binary_little_endian PLY is supported")
        n = int(re.search(r"element vertex (\d+)", text).group(1))
        names = re.findall(r"property float (\w+)", text)
        data = np.fromfile(f, dtype=np.float32, count=n * len(names)).reshape(n, len(names))
    return {k: data[:, i] for i, k in enumerate(names)}


def to_splat(v: dict, metres_per_unit: float, min_opacity: float) -> tuple[bytes, dict]:
    xyz = np.stack([v["x"], v["y"], v["z"]], 1) * metres_per_unit
    scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)) * metres_per_unit
    opacity = 1 / (1 + np.exp(-v["opacity"]))
    rgb = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)
    rot /= np.linalg.norm(rot, axis=1, keepdims=True) + 1e-12

    keep = (opacity >= min_opacity) & np.isfinite(xyz).all(1) & np.isfinite(scale).all(1)
    xyz, scale, opacity, rgb, rot = xyz[keep], scale[keep], opacity[keep], rgb[keep], rot[keep]
    # Largest / most opaque first, so progressive loading shows the main structure early.
    order = np.argsort(-(scale.prod(1) * opacity))
    xyz, scale, opacity, rgb, rot = xyz[order], scale[order], opacity[order], rgb[order], rot[order]

    rec = np.zeros(len(xyz), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    rec["p"] = xyz
    rec["s"] = scale
    rec["c"][:, :3] = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    rec["c"][:, 3] = np.clip(opacity * 255, 0, 255).astype(np.uint8)
    rec["r"] = np.clip(rot * 128 + 128, 0, 255).astype(np.uint8)
    stats = {"gaussians_in": int(len(keep)), "gaussians_out": int(len(xyz)),
             "bounds_min": xyz.min(0).round(2).tolist(), "bounds_max": xyz.max(0).round(2).tolist()}
    return rec.tobytes(), stats


# ---------------------------------------------------------------- compact format with view-dependent colour
# The .splat format keeps one colour per Gaussian. Splatfacto also learns how the colour changes with the
# viewing direction (spherical harmonics, SH); dropping it costs ~3.5 dB PSNR on the garage model
# (27.6 -> 24.0). The browser library renders SH up to degree 2, so the compact file keeps degree 1 and 2
# (8 coefficients per colour channel), quantised to fit an e-mail attachment:
#   position float32 (a few far-away Gaussians make the bounding box km wide, so 16-bit positions would be
#   too coarse), log-scale float16, rotation int8, base colour float16, opacity uint8, SH int8 with one
#   scale per file.  ~53 bytes per Gaussian instead of ~250 in the .ply.
COMPACT_MAGIC = b"D3SH"


def floater_mask(opacity, scale_max, span):
    """Gaussians that are almost transparent, or large and faint (removing them did not change PSNR on the
    garage model, see docs/drone360/pipeline.md)."""
    return (opacity < 0.05) | ((scale_max > 0.02 * span) & (opacity < 0.3))


def quantize(xyz, log_scale, rot, f_dc, opacity, sh, sh_scale=None):
    """Quantise all attributes. Returns the integer arrays and the parameters needed to decode them."""
    lo, hi = xyz.min(0), xyz.max(0)
    pos = xyz.astype(np.float32)
    rot = rot / (np.linalg.norm(rot, axis=1, keepdims=True) + 1e-12)
    rot_q = np.clip(np.round(rot * 127), -127, 127).astype(np.int8)
    op_q = np.clip(np.round(opacity * 255), 1, 254).astype(np.uint8)
    if sh_scale is None:
        sh_scale = float(np.percentile(np.abs(sh), 99.9)) if sh.size else 1.0
    sh_q = np.clip(np.round(sh / max(sh_scale, 1e-9) * 127), -127, 127).astype(np.int8)
    return {"pos": pos, "scale": log_scale.astype(np.float16), "rot": rot_q, "dc": f_dc.astype(np.float16),
            "op": op_q, "sh": sh_q, "lo": lo, "hi": hi, "sh_scale": sh_scale}


def dequantize(q):
    """Inverse of quantize (what the browser reconstructs); used to measure the quantisation loss."""
    xyz = q["pos"].astype(np.float64)
    rot = q["rot"].astype(np.float32) / 127
    rot /= np.linalg.norm(rot, axis=1, keepdims=True) + 1e-12
    return (xyz, q["scale"].astype(np.float32), rot, q["dc"].astype(np.float32),
            q["op"].astype(np.float32) / 255, q["sh"].astype(np.float32) / 127 * q["sh_scale"])


def to_compact(v: dict, metres_per_unit: float, sh_degree: int = 2, overview: tuple | None = None):
    """PLY attributes -> compact binary (header + one block per attribute, which compresses well).
    With overview=(path, up), also returns the overview model (no ceiling) in the same format, as
    (data, stats, overview_data, cut); the browser library renders every model of a page with the lowest
    SH degree among them, so the overview must carry the same colour data."""
    xyz = np.stack([v["x"], v["y"], v["z"]], 1) * metres_per_unit
    log_scale = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1) + np.log(metres_per_unit)
    opacity = 1 / (1 + np.exp(-v["opacity"]))
    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    n_rest = sum(1 for k in v if k.startswith("f_rest_"))
    per_ch = n_rest // 3                                  # 15 for a degree-3 model
    K = {0: 0, 1: 3, 2: 8}[min(sh_degree, 2)]
    K = min(K, per_ch)
    # PLY order is channel-major: f_rest_{c * per_ch + k}
    sh = np.stack([np.stack([v[f"f_rest_{c * per_ch + k}"] for k in range(K)], 1) for c in range(3)], 1) \
        if K else np.zeros((len(xyz), 3, 0), np.float32)
    ok = np.isfinite(xyz).all(1) & np.isfinite(log_scale).all(1)
    span = float(np.linalg.norm(np.percentile(xyz[ok], 99, 0) - np.percentile(xyz[ok], 1, 0)))
    keep = ok & ~floater_mask(opacity, np.exp(log_scale).max(1), span)
    order = np.argsort(-(np.exp(log_scale[keep]).prod(1) * opacity[keep]))
    sel = np.flatnonzero(keep)[order]
    def pack(idx):
        q = quantize(xyz[idx], log_scale[idx], rot[idx], f_dc[idx], opacity[idx], sh[idx])
        header = (COMPACT_MAGIC + struct.pack("<III", 2, len(idx), K)
                  + struct.pack("<7f", *q["lo"], *q["hi"], q["sh_scale"]))
        return header + b"".join(q[k].tobytes() for k in ("pos", "scale", "rot", "dc", "op", "sh"))

    data = pack(sel)
    stats = {"gaussians_in": int(len(xyz)), "gaussians_out": int(len(sel)), "floaters_removed": int(ok.sum() - keep.sum()),
             "sh_coeffs_per_channel": K, "bytes": len(data)}
    if overview is None:
        return data, stats
    mask, cut = overview_mask(xyz[sel], opacity[sel], *overview)
    if not mask.any():                                    # nothing left to show from above: no overview
        return data, stats, None, cut
    return data, stats, pack(sel[mask]), cut


def flight_path(transforms: Path, dataparser: Path, crops: int, metres_per_unit: float) -> tuple[list, list]:
    """Camera centre of each 360 frame in model coordinates (mean of its crops), in flight order,
    and the world "up" direction (mean of all camera up vectors; the 8 crops of a frame tilt up and down
    symmetrically, so their mean up is the true vertical)."""
    tj = json.loads(transforms.read_text(encoding="utf-8"))
    dp = json.loads(dataparser.read_text(encoding="utf-8"))
    T = np.array(dp["transform"], float)
    s = float(dp["scale"])
    # dataparser_transforms.json maps the ORIGINAL COLMAP frame to the model frame: it already contains the
    # "applied_transform" that ns-process-data put into transforms.json, so undo that one first.
    if "applied_transform" in tj:
        A = np.eye(4)
        A[:3] = np.array(tj["applied_transform"], float)
        T = (np.vstack([T, [0, 0, 0, 1]]) @ np.linalg.inv(A))[:3]
    groups: dict = {}
    ups = []
    for fr in tj["frames"]:
        k = (int(re.search(r"(\d+)", Path(fr["file_path"]).stem).group(1)) - 1) // crops
        M = np.array(fr["transform_matrix"], float)
        c = M[:3, 3]
        ups.append(T[:, :3] @ M[:3, 1])
        groups.setdefault(k, []).append((T[:, :3] @ c + T[:, 3]) * s)
    up = np.mean(ups, 0)
    up /= np.linalg.norm(up)
    return [(np.mean(groups[k], 0) * metres_per_unit).round(3).tolist() for k in sorted(groups)], up.round(4).tolist()


def estimated_metres_per_unit(path_units: list, seconds: float, speed: float = 3.0) -> float | None:
    """Scale for a flight without telemetry: assume the drone flew at `speed` m/s on average.
    Only an estimate (good to a factor of ~2), but the viewer's walking speed, chase distance and overview are
    tuned in metres and are unusable in raw COLMAP units (a whole flight can be ~1 unit long)."""
    p = np.asarray(path_units, float)
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0
    if length <= 0 or seconds <= 0:
        return None
    return speed * seconds / length


def overview_mask(xyz: np.ndarray, opacity: np.ndarray, path: list, up: list, keep: float = 0.5) -> tuple[np.ndarray, float]:
    """Which Gaussians form the model without its ceiling, for the overview from above.
    `xyz` / `opacity` must be sorted by importance (most important first).

    The ceiling height is the densest layer of opaque Gaussians above the flight path (within 4 m of it
    horizontally); everything from 0.25 m below that layer up is removed. Only the `keep` most important
    Gaussians are kept, to keep the file small, and only those near the path horizontally and above the
    floor, so the map is not hidden by stray floaters. Floor and radius follow the height of the flight above
    the ground, measured from the model: 3 m below and 8 m around the path for a low indoor flight, more for a
    flight high above the ground (outdoors), where the ground is far below the path and seen far to the side.
    """
    u = np.asarray(up, float)
    u /= np.linalg.norm(u)
    P = np.asarray(path, float)
    h, hp = xyz @ u, P @ u
    flat = xyz - np.outer(h, u)
    flat_path = P[:: max(1, len(P) // 80)] - np.outer(P[:: max(1, len(P) // 80)] @ u, u)
    dist = np.zeros(len(xyz))
    for i in range(0, len(xyz), 200000):                      # horizontal distance to the path, in chunks
        dist[i:i + 200000] = np.linalg.norm(flat[i:i + 200000, None, :] - flat_path[None], axis=2).min(1)
    solid = (dist < 4.0) & (opacity > 128 / 255)
    above = h[solid] - hp.max()
    hist, edges = np.histogram(above[(above > 0) & (above < 5)], bins=50, range=(0, 5))
    if hist.sum() > 1000 and hist.max() > 3 * np.median(hist):
        cut = hp.max() + edges[hist.argmax()] - 0.25
    else:
        cut = hp.max() + 1.0                                  # no clear ceiling (e.g. outdoors)
    # ground: the densest layer of opaque Gaussians below the path (within 4 m of it horizontally), found the
    # same way as the ceiling; without a clear layer, the indoor default (3 m below the path) is kept
    depth = hp.min() - h[solid]
    dh, de = np.histogram(depth[(depth > 0) & (depth < 500)], bins=2000, range=(0, 500))
    clearance = de[dh.argmax()] if dh.sum() > 200 and dh.max() > 3 * np.median(dh[dh > 0]) else 0.0
    ground = hp.min() - clearance                            # clearance: flight height above the ground
    floor = min(hp.min() - 3.0, ground - max(1.0, 0.5 * clearance))   # outdoor ground is not flat
    radius = max(8.0, 2.0 * (hp.max() - ground))           # from the highest point: a climb sees far
    mask = np.zeros(len(xyz), bool)
    mask[: int(len(xyz) * keep)] = True
    mask &= (h < cut) & (h > floor) & (dist < radius)
    return mask, float(cut)


def overview_splat(splat: bytes, path: list, up: list, keep: float = 0.5) -> tuple[bytes, float]:
    """The overview model in the .splat format (see overview_mask)."""
    rec = np.frombuffer(splat, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    mask, cut = overview_mask(rec["p"].astype(np.float64), rec["c"][:, 3] / 255.0, path, up, keep)
    return rec[mask].tobytes(), cut


def write_standalone(out: Path, files: dict, meta: dict, title: str) -> Path:
    """One self-contained HTML file: the viewer with the model(s) and the flight path embedded (base64)."""
    import base64
    import html
    page = (Path(__file__).with_name("web") / "viewer.html").read_text(encoding="utf-8")
    page = page.replace('<h1 id="title">3D model</h1>', f'<h1 id="title">{html.escape(title)}</h1>')
    page = page.replace("<title>3D Model Viewer</title>", f"<title>{html.escape(title)}</title>")
    data = '<script type="application/json" id="meta">' + json.dumps(meta).replace("<", "\\u003c") + "</script>\n"
    for name, blob in files.items():
        data += f'<script type="text/plain" id="{name}-b64">' + base64.b64encode(blob).decode("ascii") + "</script>\n"
    page = page.replace('<script type="module">', data + '<script type="module">', 1)
    f = out / "viewer_standalone.html"
    f.write_text(page, encoding="utf-8")
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="run folder name under runs/, or a path to a run folder")
    ap.add_argument("--metres-per-unit", type=float, help="override the scale (default: from the telemetry step)")
    ap.add_argument("--min-opacity", type=float, default=0.02)
    ap.add_argument("--crops", type=int, default=8)
    ap.add_argument("--standalone", action="store_true",
                    help="also write viewer_standalone.html: one file with the model inside, opened by double-click "
                         "(no server needed; the browser needs internet once for the 3D library)")
    ap.add_argument("--title", default="3D model", help="title shown in the viewer")
    ap.add_argument("--no-overview", action="store_true",
                    help="do not write the overview model (the model without its ceiling, seen from above)")
    ap.add_argument("--sh-degree", type=int, default=2, choices=[0, 1, 2],
                    help="view-dependent colour kept for the browser (default 2, the most the browser library renders; "
                         "0 = one colour per Gaussian, the older and smaller .splat file)")
    ap.add_argument("--ply", help="model to export (default: <run>/export/splat.ply)")
    ap.add_argument("--assume-speed", type=float, default=3.0,
                    help="flights without telemetry: scale the model so the drone's mean speed is this many m/s")
    ap.add_argument("--no-collision", action="store_true",
                    help="do not write the collision map (solid walls in free flight, see collision.py)")
    ap.add_argument("--collision-voxel", type=float, default=0.2, help="collision map voxel size in metres (default 0.2)")
    a = ap.parse_args(argv)
    rd = Path(a.run)
    if not rd.exists():
        from drone360.common import KIT
        rd = KIT / "runs" / a.run
    ply = Path(a.ply) if a.ply else rd / "export" / "splat.ply"
    dps = sorted((rd / "outputs").glob("*/splatfacto/*/dataparser_transforms.json"))
    if not ply.exists() or not dps:
        print(f"no exported model in {rd} (run the export step first)")
        return 1
    mpu = a.metres_per_unit
    estimated = False
    if mpu is None:
        steps = json.loads((rd / "state" / "steps.json").read_text(encoding="utf-8")) if (rd / "state" / "steps.json").exists() else {}
        tel = steps.get("telemetry", {}).get("result", {}).get("scale_m_per_colmap_unit")
        dp_scale = json.loads(dps[-1].read_text(encoding="utf-8"))["scale"]
        mpu = float(tel) / float(dp_scale) if tel else 1.0
        if not tel:
            fr = steps.get("sfm", {}).get("result", {})
            fr = fr if "frames_fps" in fr else steps.get("frames", {}).get("result", {})
            seconds = (fr.get("frames", 0) - 1) / fr["frames_fps"] if fr.get("frames_fps") else 0.0
            est = estimated_metres_per_unit(flight_path(rd / "dataset" / "transforms.json", dps[-1], a.crops, 1.0)[0],
                                            seconds, a.assume_speed)
            if est:
                mpu, estimated = est, True
                print(f"no telemetry: scale estimated from a mean speed of {a.assume_speed} m/s over {seconds:.1f} s")
    out = rd / "web"
    out.mkdir(exist_ok=True)
    v = read_ply(ply)
    data, stats = to_splat(v, mpu, a.min_opacity)      # still written: used for the overview model
    (out / "scene.splat").write_bytes(data)
    path, up = flight_path(rd / "dataset" / "transforms.json", dps[-1], a.crops, mpu)
    meta = {"metres_per_unit": round(mpu, 5), "up": up, "path": path, **stats}
    if estimated:
        meta["scale_estimated"] = True
    files = {"scene": data}
    if a.sh_degree > 0:
        compact, cst, top_c, cut_c = to_compact(v, mpu, a.sh_degree, overview=(path, up))
        packed = zlib.compress(compact, 9)
        (out / "scene.d3sh").write_bytes(packed)
        files["scene"] = packed
        meta.update({"scene_format": "compact", "deflate": True, "sh_degree": a.sh_degree, "compact": cst})
        print(f"view-dependent colour (SH degree {a.sh_degree}): {cst['gaussians_out']} Gaussians, "
              f"{cst['floaters_removed']} floaters removed, {len(packed) / 1e6:.1f} MB")
    if not a.no_overview and a.sh_degree > 0 and top_c is None:
        print("overview model: empty after the ceiling cut, skipped")
    elif not a.no_overview and a.sh_degree > 0:
        top = zlib.compress(top_c, 9)
        (out / "top.d3sh").write_bytes(top)
        files["top"] = top
        meta["overview"] = {"cut_height": round(cut_c, 3)}
        print(f"overview model: ceiling cut at {cut_c:.2f} m ({len(top) / 1e6:.1f} MB)")
    elif not a.no_overview:
        top, cut = overview_splat(data, path, up)
        (out / "top.splat").write_bytes(top)
        files["top"] = top
        meta["overview"] = {"cut_height": round(cut, 3)}
        print(f"overview model: ceiling cut at {cut:.2f} m, {len(top) // 32} Gaussians ({len(top) / 1e6:.1f} MB)")
    if not a.no_collision:
        from drone360 import collision
        xyz = np.stack([v["x"], v["y"], v["z"]], 1) * mpu
        opacity = 1 / (1 + np.exp(-np.asarray(v["opacity"], float)))
        scale_max = np.exp(np.max(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1), 1)) * mpu
        grid, origin, cst = collision.build(xyz, opacity, scale_max, path, up, voxel=a.collision_voxel)
        occ, head = collision.encode(grid, origin, cst["voxel_m"])
        (out / "occ.bin").write_bytes(occ)
        files["occ"] = occ
        meta["collision"] = {**head, "stats": cst}
        print(f"collision map: {cst['solid_voxels']} solid voxels of {cst['voxel_m']} m ({len(occ) / 1e3:.0f} KB); "
              f"rays from the path that hit a wall within 40 m: {cst['ray_hit_pct']}%, "
              f"path points with an obstacle within reach before clearing: {cst['path_blocked_pct']}%")
    (out / "path.json").write_text(json.dumps(meta), encoding="utf-8")
    import shutil
    shutil.copyfile(Path(__file__).with_name("web") / "viewer.html", out / "index.html")
    if a.standalone:
        f = write_standalone(out, files, meta, a.title)
        print(f"standalone viewer: {f} ({f.stat().st_size / 1e6:.1f} MB)")
    print(f"{stats['gaussians_out']} Gaussians -> {out / 'scene.splat'} ({len(data) / 1e6:.1f} MB), "
          f"{len(path)} path points, {mpu:.3f} m per model unit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
