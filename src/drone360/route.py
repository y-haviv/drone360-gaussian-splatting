"""Plan a flight route through a trained model's collision map.

    python -m drone360.route <run_name or web folder> [--goals 4] [--clearance 0.2]

Reads the browser export of a run (web/path.json and web/occ.bin, written by web_export with its collision map)
and plans a mission on it: start where the flight started, visit the --goals places of the flown path that are
farthest apart (in the order the drone reached them) and come back. Output in <run>/route/: route.json (the
route, its legs and lengths, its distance from the walls) and route.png (a floor plan at flight height with the
flown path and the planned route). The route is also added to web/path.json and, when present, to
web/viewer_standalone.html, where "Show path" draws it in blue next to the flown path.

How the route is found:
  * a voxel is free when no solid voxel lies within --clearance of it; the flown path itself is always free
    (the drone was there, even where the map closes a narrow doorway);
  * heights are limited to the band the drone flew in (+-0.4 m), so the route does not leave through a ceiling;
  * A* (26 neighbours) on that grid, where a step closer than WANT (0.5 m) to a wall costs up to 5 times more,
    so the route keeps to the middle of corridors and doorways;
  * the voxel path is shortened by straight segments that never come closer to the walls than the part of
    the path they replace (capped at WANT).
Distances are in metres, in the frame of the web export (the model scaled by the telemetry).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import sys
import zlib
from pathlib import Path

import numpy as np

WANT = 0.5          # preferred distance from walls (m)
PENALTY = 4.0       # a step right next to a wall costs 1 + PENALTY times its length
BAND = 0.4          # allowed height above / below the flown heights (m)
DMAX = 1.0          # distance field cap (m)
NB = [(i, j, k, math.sqrt(i * i + j * j + k * k)) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
      if (i, j, k) != (0, 0, 0)]


def load_map(web: Path):
    """Solid grid, origin, voxel size, flown path and up vector from a web export."""
    meta = json.loads((web / "path.json").read_text(encoding="utf-8"))
    if "collision" not in meta:
        raise ValueError(f"{web} has no collision map (export without --no-collision)")
    c = meta["collision"]
    n = int(np.prod(c["dims"]))
    bits = np.unpackbits(np.frombuffer(zlib.decompress((web / "occ.bin").read_bytes()), np.uint8))
    solid = bits[:n].reshape(c["dims"]).astype(bool)
    up = np.asarray(meta["up"], float)
    return solid, np.asarray(c["origin"], float), float(c["voxel"]), np.asarray(meta["path"], float), up / np.linalg.norm(up)


def _shift(m: np.ndarray, axis: int, step: int) -> np.ndarray:
    """m moved by one cell along axis (no wrap-around; the new edge is False)."""
    out = np.zeros_like(m)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    if step > 0:
        src[axis], dst[axis] = slice(0, -1), slice(1, None)
    else:
        src[axis], dst[axis] = slice(1, None), slice(0, -1)
    out[tuple(dst)] = m[tuple(src)]
    return out


def distance_field(solid: np.ndarray, voxel: float, dmax: float = DMAX) -> np.ndarray:
    """Distance (m) from every voxel to the nearest solid voxel, in 6-neighbour steps, capped at dmax."""
    dist = np.full(solid.shape, dmax, np.float32)
    dist[solid] = 0.0
    front = solid.copy()
    for k in range(1, int(round(dmax / voxel)) + 1):
        grown = front.copy()
        for ax in range(3):
            grown |= _shift(front, ax, 1) | _shift(front, ax, -1)
        dist[grown & ~front] = k * voxel
        front = grown
    return dist


def dense(path: np.ndarray, step: float) -> np.ndarray:
    pts = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.asarray(pts)


def _length(pts) -> float:
    p = np.asarray(pts, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def plan(solid, origin, voxel, path, up, goals: int = 4, clearance: float = 0.2) -> dict:
    """The mission route (see the module docstring) as a dict ready for route.json."""
    shape = np.array(solid.shape)
    dist = distance_field(solid, voxel)
    cell = lambda p: tuple(np.floor((np.asarray(p) - origin) / voxel).astype(int))
    inside = lambda c: all(0 <= x < s for x, s in zip(c, shape))
    centre = lambda c: (np.array(c) + 0.5) * voxel + origin
    # free space: clear of walls by `clearance`, within the flown height band, plus the flown path itself
    idx = np.indices(solid.shape).reshape(3, -1).T
    hc = (((idx + 0.5) * voxel + origin) @ up).reshape(solid.shape)
    ph = path @ up
    free = (dist >= clearance + voxel / 2) & (hc >= ph.min() - BAND) & (hc <= ph.max() + BAND)
    flown = dense(path, voxel / 2)
    for p in flown:
        c = cell(p)
        if inside(c):
            free[c] = True
    pen = 1.0 + PENALTY * np.clip((WANT - dist) / WANT, 0, 1)
    # the free space connected to the start
    start = cell(path[0])
    reach = np.zeros_like(free)
    reach[start] = True
    stack = [start]
    while stack:
        u = stack.pop()
        for di, dj, dk, _ in NB:
            v = (u[0] + di, u[1] + dj, u[2] + dk)
            if inside(v) and free[v] and not reach[v]:
                reach[v] = True
                stack.append(v)

    def astar(a, b):
        g, prev, pq = {a: 0.0}, {}, [(0.0, a)]
        while pq:
            _, u = heapq.heappop(pq)
            if u == b:
                break
            for di, dj, dk, w in NB:
                v = (u[0] + di, u[1] + dj, u[2] + dk)
                if inside(v) and reach[v]:
                    ng = g[u] + w * pen[v]
                    if ng < g.get(v, math.inf):
                        g[v], prev[v] = ng, u
                        heapq.heappush(pq, (ng + math.dist(v, b), v))
        if a != b and b not in prev:
            return None
        out = [b]
        while out[-1] != a:
            out.append(prev[out[-1]])
        return out[::-1]

    def seg_clear(p, q):
        """Smallest distance to the walls along the straight segment p-q."""
        best = DMAX
        for t in np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(q - p) / (voxel / 2))))):
            c = cell(p + (q - p) * t)
            if not inside(c):
                return 0.0
            best = min(best, float(dist[c]))
        return best

    def shorten(pts):
        seg = [seg_clear(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and seg_clear(pts[i], pts[j]) < min(WANT, min(seg[i:j])) - 1e-6:
                j -= 1
            out.append(pts[j])
            i = j
        return out

    # goals: farthest-point sampling over the reachable flown positions, visited in flight order
    ok = np.array([inside(cell(p)) and reach[cell(p)] for p in path])
    cand = np.nonzero(ok)[0]
    chosen = []
    d = np.linalg.norm(path[cand] - path[0], axis=1)
    for _ in range(min(goals, len(cand) - 1)):
        k = int(cand[int(d.argmax())])
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(path[cand] - path[k], axis=1))
    stops = [0] + sorted(chosen) + [0]
    legs, route = [], []
    for a, b in zip(stops[:-1], stops[1:]):
        cp = astar(cell(path[a]), cell(path[b]))
        if cp is None:
            continue
        pts = [centre(c) for c in cp]
        pts[0], pts[-1] = path[a].copy(), path[b].copy()
        pts = shorten(pts)
        legs.append({"from": a, "to": b, "length_m": round(_length(pts), 2),
                     "flown_between_m": round(_length(path[a:b + 1]), 2) if b > a else None,
                     "points": [[round(float(x), 4) for x in p] for p in pts]})
        route += [[round(float(x), 4) for x in p] for p in (pts if not route else pts[1:])]
    clear = np.array([dist[cell(p)] for p in dense(np.asarray(route), 0.1)]) if len(route) > 1 else np.zeros(1)
    flown_clear = np.array([dist[cell(p)] for p in flown if inside(cell(p))])
    def stats(c):
        return {"median_m": round(float(np.median(c)), 2), "below_0.3m_pct": round(100 * float((c < 0.3).mean()), 1),
                "below_0.2m_pct": round(100 * float((c < 0.2).mean()), 1)}
    return {"goals_path_index": sorted(chosen), "goals": [[round(float(x), 4) for x in path[g]] for g in sorted(chosen)],
            "clearance_m": clearance, "voxel_m": voxel, "legs": legs, "route": route,
            "route_length_m": round(_length(route), 2), "flown_length_m": round(_length(path), 2),
            "route_wall_distance": stats(clear), "flown_wall_distance": stats(flown_clear),
            "reachable_volume_m3": round(float(reach.sum()) * voxel ** 3, 1)}


def figure(solid, origin, voxel, path, up, res: dict, px_per_m: int = 22):
    """Floor plan at flight height (walls within 0.35 m of the height of the nearest flown point), the flown path
    (yellow), the planned route (blue), take-off (green square) and the goals (red rings)."""
    from PIL import Image, ImageDraw, ImageFont
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    route = np.asarray(res["route"]) if res["route"] else path[:1]
    allp = np.vstack([path, route])
    u0, u1 = (allp @ e1).min() - 4, (allp @ e1).max() + 4
    v0, v1 = (allp @ e2).min() - 7, (allp @ e2).max() + 3
    R = px_per_m
    W, H = int((u1 - u0) * R), int((v1 - v0) * R)
    ph = path @ up
    sc = (np.argwhere(solid) + 0.5) * voxel + origin
    sc = sc[(sc @ up >= ph.min() - 0.5) & (sc @ up <= ph.max() + 0.5)]
    p2 = np.stack([path @ e1, path @ e2], 1)
    keep = np.zeros(len(sc), bool)
    for s in range(0, len(sc), 20000):
        q = sc[s:s + 20000]
        nn = np.argmin(((np.stack([q @ e1, q @ e2], 1)[:, None, :] - p2[None]) ** 2).sum(-1), 1)
        keep[s:s + 20000] = np.abs(q @ up - ph[nn]) < 0.35
    sc = sc[keep]
    den = np.zeros((H, W))
    x = ((sc @ e1 - u0) * R).astype(int)
    y = ((v1 - sc @ e2) * R).astype(int)
    m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    np.add.at(den, (y[m], x[m]), 1)
    r = max(1, int(round(voxel * R / 2)))
    pad = np.pad(den, r)
    den = sum(pad[r + a:r + a + H, r + b:r + b + W] for a in range(-r, r + 1) for b in range(-r, r + 1))
    img = (255 - np.clip(den / 3, 0, 1)[..., None] * 170).astype(np.uint8).repeat(3, 2)
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    px = lambda p: ((p @ e1 - u0) * R, (v1 - p @ e2) * R)
    dr.line([px(p) for p in path], fill=(230, 170, 20), width=4)
    if len(res["route"]) > 1:
        dr.line([px(p) for p in route], fill=(20, 120, 220), width=6)
    for i, g in enumerate(res["goals"]):
        x0, y0 = px(np.asarray(g))
        dr.ellipse([x0 - 9, y0 - 9, x0 + 9, y0 + 9], outline=(200, 30, 30), width=4)
        dr.text((x0 + 12, y0 - 10), str(i + 1), fill=(200, 30, 30), font=font)
    x0, y0 = px(path[0])
    dr.rectangle([x0 - 8, y0 - 8, x0 + 8, y0 + 8], fill=(30, 160, 60))
    lx, ly = 14, 12
    dr.rectangle([lx - 6, ly - 6, lx + 300, ly + 112], fill=(255, 255, 255), outline=(120, 120, 120))
    dr.rectangle([lx, ly + 4, lx + 26, ly + 18], fill=(85, 85, 85))
    dr.text((lx + 36, ly), "walls at flight height", fill=(0, 0, 0), font=font)
    dr.line([(lx, ly + 36), (lx + 26, ly + 36)], fill=(230, 170, 20), width=4)
    dr.text((lx + 36, ly + 26), f"flown path ({res['flown_length_m']:.0f} m)", fill=(0, 0, 0), font=font)
    dr.line([(lx, ly + 62), (lx + 26, ly + 62)], fill=(20, 120, 220), width=6)
    dr.text((lx + 36, ly + 52), f"planned route ({res['route_length_m']:.0f} m)", fill=(0, 0, 0), font=font)
    dr.rectangle([lx + 6, ly + 82, lx + 20, ly + 96], fill=(30, 160, 60))
    dr.ellipse([lx + 30, ly + 80, lx + 48, ly + 98], outline=(200, 30, 30), width=3)
    dr.text((lx + 56, ly + 78), f"take-off / goals 1-{len(res['goals'])}", fill=(0, 0, 0), font=font)
    sx, sy = W - 14 - 5 * R, H - 24
    dr.line([(sx, sy), (sx + 5 * R, sy)], fill=(0, 0, 0), width=4)
    dr.text((sx + 5 * R / 2 - 14, sy - 26), "5 m", fill=(0, 0, 0), font=font)
    return im


def add_to_web(web: Path, route: list) -> list[str]:
    """Put the route into web/path.json and, when present, into the meta embedded in viewer_standalone.html."""
    done = []
    meta = json.loads((web / "path.json").read_text(encoding="utf-8"))
    meta["route"] = route
    (web / "path.json").write_text(json.dumps(meta), encoding="utf-8")
    done.append("path.json")
    sa = web / "viewer_standalone.html"
    if sa.exists():
        page = sa.read_text(encoding="utf-8")
        pat = re.compile(r'(<script type="application/json" id="meta">)(.*?)(</script>)', re.S)
        m = pat.search(page)
        if m:
            emb = json.loads(m.group(2))
            emb["route"] = route
            new = json.dumps(emb).replace("<", "\\u003c")
            page = page[:m.start(2)] + new + page[m.end(2):]
            sa.write_text(page, encoding="utf-8")
            done.append(sa.name)
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="run folder name under runs/, a run folder, or a web export folder")
    ap.add_argument("--goals", type=int, default=4, help="places of the flown path to visit (default 4)")
    ap.add_argument("--clearance", type=float, default=0.2, help="minimum distance from the walls, m (default 0.2)")
    ap.add_argument("--out", help="output folder (default <run>/route)")
    ap.add_argument("--no-web", action="store_true", help="do not add the route to the web export")
    a = ap.parse_args(argv)
    p = Path(a.run)
    if not p.exists():
        from drone360.common import KIT
        p = KIT / "runs" / a.run
    web = p if (p / "path.json").exists() else p / "web"
    if not (web / "path.json").exists():
        print(f"no web export in {p} (run web_export first)")
        return 1
    solid, origin, voxel, path, up = load_map(web)
    res = plan(solid, origin, voxel, path, up, a.goals, a.clearance)
    out = Path(a.out) if a.out else web.parent / "route"
    out.mkdir(parents=True, exist_ok=True)
    (out / "route.json").write_text(json.dumps(res), encoding="utf-8")
    figure(solid, origin, voxel, path, up, res).save(out / "route.png")
    for leg in res["legs"]:
        flown = f", flown {leg['flown_between_m']} m" if leg["flown_between_m"] else ""
        print(f"leg {leg['from']} -> {leg['to']}: {leg['length_m']} m{flown}")
    rw, fw = res["route_wall_distance"], res["flown_wall_distance"]
    print(f"route {res['route_length_m']} m (flown {res['flown_length_m']} m); distance from the walls: "
          f"median {rw['median_m']} m, closer than 0.3 m {rw['below_0.3m_pct']}% of the route "
          f"(flown path {fw['below_0.3m_pct']}%)")
    if not a.no_web:
        print("route added to", ", ".join(add_to_web(web, res["route"])))
    print("wrote", out / "route.json", out / "route.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
