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
import sys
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


def overview_splat(splat: bytes, path: list, up: list, keep: float = 0.5) -> tuple[bytes, float]:
    """The model without its ceiling, for the overview from above.

    The ceiling height is the densest layer of opaque Gaussians above the flight path (within 4 m of it
    horizontally); everything from 0.25 m below that layer up is removed. Only the `keep` most important
    Gaussians are kept (the .splat file is already sorted by importance), to keep the file small, and only
    those within 8 m of the path horizontally and above the floor, so the map is not hidden by stray floaters.
    """
    rec = np.frombuffer(splat, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    u = np.asarray(up, float)
    u /= np.linalg.norm(u)
    P = np.asarray(path, float)
    h, hp = rec["p"] @ u, P @ u
    flat = rec["p"] - np.outer(h, u)
    flat_path = P[:: max(1, len(P) // 80)] - np.outer(P[:: max(1, len(P) // 80)] @ u, u)
    near = np.zeros(len(rec), bool)
    for i in range(0, len(rec), 200000):                      # horizontal distance to the path, in chunks
        d = np.linalg.norm(flat[i:i + 200000, None, :] - flat_path[None], axis=2).min(1)
        near[i:i + 200000] = d < 4.0
    solid = near & (rec["c"][:, 3] > 128)
    above = h[solid] - hp.max()
    hist, edges = np.histogram(above[(above > 0) & (above < 5)], bins=50, range=(0, 5))
    if hist.sum() > 1000 and hist.max() > 3 * np.median(hist):
        cut = hp.max() + edges[hist.argmax()] - 0.25
    else:
        cut = hp.max() + 1.0                                  # no clear ceiling (e.g. outdoors)
    # keep what is near the flight (removes far-away floaters that would hide the map from above)
    floor = hp.min() - 3.0
    top = rec[: int(len(rec) * keep)]
    th = top["p"] @ u
    tflat = top["p"] - np.outer(th, u)
    tnear = np.zeros(len(top), bool)
    for i in range(0, len(top), 200000):
        d = np.linalg.norm(tflat[i:i + 200000, None, :] - flat_path[None], axis=2).min(1)
        tnear[i:i + 200000] = d < 8.0
    top = top[(th < cut) & (th > floor) & tnear]
    return top.tobytes(), float(cut)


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
    a = ap.parse_args(argv)
    rd = Path(a.run)
    if not rd.exists():
        from drone360.common import KIT
        rd = KIT / "runs" / a.run
    ply = rd / "export" / "splat.ply"
    dps = sorted((rd / "outputs").glob("*/splatfacto/*/dataparser_transforms.json"))
    if not ply.exists() or not dps:
        print(f"no exported model in {rd} (run the export step first)")
        return 1
    mpu = a.metres_per_unit
    if mpu is None:
        steps = json.loads((rd / "state" / "steps.json").read_text(encoding="utf-8")) if (rd / "state" / "steps.json").exists() else {}
        tel = steps.get("telemetry", {}).get("result", {}).get("scale_m_per_colmap_unit")
        dp_scale = json.loads(dps[-1].read_text(encoding="utf-8"))["scale"]
        mpu = float(tel) / float(dp_scale) if tel else 1.0
    out = rd / "web"
    out.mkdir(exist_ok=True)
    data, stats = to_splat(read_ply(ply), mpu, a.min_opacity)
    (out / "scene.splat").write_bytes(data)
    path, up = flight_path(rd / "dataset" / "transforms.json", dps[-1], a.crops, mpu)
    meta = {"metres_per_unit": round(mpu, 5), "up": up, "path": path, **stats}
    files = {"scene": data}
    if not a.no_overview:
        top, cut = overview_splat(data, path, up)
        (out / "top.splat").write_bytes(top)
        files["top"] = top
        meta["overview"] = {"cut_height": round(cut, 3)}
        print(f"overview model: ceiling cut at {cut:.2f} m, {len(top) // 32} Gaussians ({len(top) / 1e6:.1f} MB)")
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
