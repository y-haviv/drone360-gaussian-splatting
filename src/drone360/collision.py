"""Collision map for flying inside a trained model: which space is solid and which is free.

The model is a cloud of Gaussians, not a surface, so the map is built on a voxel grid (default 0.2 m):
  1. a voxel is solid when it holds the centre of at least one opaque, small Gaussian (large, faint Gaussians
     are fog or background, not walls);
  2. small isolated groups of solid voxels are dropped (floaters: a few Gaussians in the air);
  3. holes in the floor (and, indoors, the ceiling) are closed from the surrounding floor / ceiling height;
  4. the solid space is grown by one voxel, to close the small holes in thin walls;
  5. a tube around the flight path is cleared: the drone flew there, so that space is free by definition.

Quality is measured on the model itself (no extra data needed):
  * path_blocked_pct: path points that had solid space within the tube radius before step 5 (false obstacles
    on the path that really was flown; low is good);
  * ray_hit_pct: rays cast from the path (16 level directions, up and down) that hit something within 40 m
    (a closed space such as a car park should be close to 100%).

The grid is written as a bit array (1 = solid, x-major order: index = (i * ny + j) * nz + k), compressed with
deflate, for the web viewer.
"""
from __future__ import annotations

import zlib
from collections import deque

import numpy as np

N26 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])


def solid_voxels(xyz: np.ndarray, opacity: np.ndarray, scale_max: np.ndarray, voxel: float,
                 min_opacity: float = 0.3, max_scale: float = 1.0, region: tuple | None = None):
    """Grid (bool array), its origin, from the Gaussian centres (all in metres; opacity 0..1). Only centres
    inside region = (low corner, high corner) are used: far background (sky, distant hills) is not an obstacle."""
    keep = (opacity > min_opacity) & (scale_max < max_scale)
    if region is not None:
        keep &= ((xyz >= region[0]) & (xyz <= region[1])).all(1)
    k = np.floor(xyz[keep] / voxel).astype(np.int64)
    box = k if len(k) else np.floor(np.asarray(region if region is not None else [[0, 0, 0]]) / voxel).astype(np.int64)
    lo = box.min(0) - 2
    dims = box.max(0) - lo + 3
    grid = np.zeros(dims, bool)
    grid[tuple((k - lo).T)] = True
    return grid, lo * voxel


def drop_small_groups(grid: np.ndarray, min_voxels: int) -> np.ndarray:
    """Remove groups of touching solid voxels (26-neighbourhood) smaller than min_voxels."""
    out = np.zeros_like(grid)
    seen = np.zeros_like(grid)
    dims = np.array(grid.shape)
    for start in map(tuple, np.argwhere(grid)):
        if seen[start]:
            continue
        seen[start] = True
        comp, q = [start], deque([start])
        while q:
            c = np.array(q.popleft())
            nb = c + N26
            nb = nb[((nb >= 0) & (nb < dims)).all(1)]
            for n in map(tuple, nb):
                if grid[n] and not seen[n]:
                    seen[n] = True
                    comp.append(n)
                    q.append(n)
        if len(comp) >= min_voxels:
            out[tuple(np.array(comp).T)] = True
    return out


def grow(grid: np.ndarray, steps: int = 1) -> np.ndarray:
    """Grow the solid space by `steps` voxels (6-neighbourhood)."""
    g = grid.copy()
    for _ in range(steps):
        h = g.copy()
        for ax in range(3):
            h[(slice(None),) * ax + (slice(1, None),)] |= g[(slice(None),) * ax + (slice(None, -1),)]
            h[(slice(None),) * ax + (slice(None, -1),)] |= g[(slice(None),) * ax + (slice(1, None),)]
        g = h
    return g


def _fill_holes(h: np.ndarray, pick) -> np.ndarray:
    """Fill NaN cells of a height map from their filled neighbours, repeatedly; `pick` (np.fmin / np.fmax)
    chooses between neighbours, so a hole takes the most conservative neighbouring height."""
    h = h.copy()
    for _ in range(sum(h.shape)):
        nan = np.isnan(h)
        if not nan.any() or nan.all():
            break
        nb = np.full(h.shape, np.nan)
        for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            r = np.roll(h, sh, ax)
            edge = [slice(None)] * 2
            edge[ax] = 0 if sh == 1 else -1
            r[tuple(edge)] = np.nan
            nb = pick(nb, r)
        h[nan] = nb[nan]
    return h


def close_floor_and_ceiling(grid: np.ndarray, origin, voxel: float, path: np.ndarray, up) -> tuple[np.ndarray, dict]:
    """Close the holes in the floor below the flight path and, indoors, in the ceiling above it.

    The drone sees the floor and ceiling at a grazing angle, so they are the thinnest parts of the model. In
    every vertical column of the grid the floor is the highest solid voxel below the flight height there (the
    height of the nearest path point) and the ceiling the lowest one above it; columns without one take the
    height of their neighbours (the lower floor / the higher ceiling, so no space is closed that might be
    free). The ceiling is closed only when most columns near the path have one (indoors); outdoors there is
    none. Needs the grid axis closest to "up" to be within ~25 degrees of it, otherwise nothing is changed."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    ax = int(np.abs(up).argmax())
    info = {"floor_filled": 0, "ceiling_filled": 0}
    if abs(up[ax]) < 0.9:
        return grid, info
    sign = 1 if up[ax] > 0 else -1
    g = np.moveaxis(grid, ax, -1)
    if sign < 0:
        g = g[..., ::-1]
    o2 = np.delete(np.asarray(origin, float), ax)
    p2 = np.delete(path, ax, 1)
    ph = (sign * (path[:, ax] - origin[ax]) if sign > 0 else (origin[ax] + grid.shape[ax] * voxel - path[:, ax])) / voxel
    nx, ny, nz = g.shape
    ci, cj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    cen = np.stack([ci, cj], -1) * voxel + voxel / 2 + o2
    # flight height of the nearest path point, and the horizontal distance to it, per column
    best = np.full((nx, ny), np.inf)
    href = np.zeros((nx, ny))
    for q, h in zip(p2, ph):
        d = np.linalg.norm(cen - q, axis=-1)
        m = d < best
        best[m], href[m] = d[m], h
    k = np.arange(nz)[None, None, :]
    below = g & (k < href[..., None])
    above = g & (k > href[..., None])
    floor = np.where(below.any(-1), nz - 1 - np.argmax(below[..., ::-1], -1), np.nan).astype(float)
    ceil = np.where(above.any(-1), np.argmax(above, -1), np.nan).astype(float)
    out = g.copy()
    filled = _fill_holes(floor, np.fmin)
    new = np.isnan(floor) & ~np.isnan(filled)
    out[ci[new], cj[new], filled[new].astype(int)] = True
    info["floor_filled"] = int(new.sum())
    near = best < 5.0
    if near.any() and (~np.isnan(ceil[near])).mean() > 0.5:
        filled = _fill_holes(ceil, np.fmax)
        new = np.isnan(ceil) & ~np.isnan(filled)
        out[ci[new], cj[new], filled[new].astype(int)] = True
        info["ceiling_filled"] = int(new.sum())
    if sign < 0:
        out = out[..., ::-1]
    return np.moveaxis(out, -1, ax), info


def dense_path(path: np.ndarray, step: float) -> np.ndarray:
    pts = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.asarray(pts)


def tube_mask(shape, origin, voxel, path: np.ndarray, radius: float) -> np.ndarray:
    """Voxels whose centre is within `radius` of the (densely sampled) flight path."""
    m = np.zeros(shape, bool)
    r = int(np.ceil(radius / voxel))
    off = np.array([(i, j, k) for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)])
    for p in dense_path(path, voxel / 2):
        c = np.floor((p - origin) / voxel).astype(int) + off
        cen = (c + 0.5) * voxel + origin
        c = c[(np.linalg.norm(cen - p, axis=1) <= radius) & ((c >= 0) & (c < shape)).all(1)]
        m[tuple(c.T)] = True
    return m


def ray_hits(grid, origin, voxel, path: np.ndarray, up: np.ndarray, max_dist: float = 40.0, every: int = 4):
    """First-hit distance of 16 level rays and one up / one down ray from every `every`-th path point."""
    u = up / np.linalg.norm(up)
    a = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(u, a)
    dirs = np.array([np.cos(t) * a + np.sin(t) * b for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)] + [u, -u])
    s = np.arange(voxel / 2, max_dist, voxel / 2)
    dims = np.array(grid.shape)
    out = np.full((len(path[::every]), len(dirs)), np.nan)
    for i, p in enumerate(path[::every]):
        pts = p[None, None] + dirs[:, None] * s[None, :, None]          # dirs x steps x 3
        idx = np.floor((pts - origin) / voxel).astype(int)
        inside = ((idx >= 0) & (idx < dims)).all(2)
        hit = np.zeros(inside.shape, bool)
        hit[inside] = grid[tuple(idx[inside].T)]
        first = hit.argmax(1)
        out[i] = np.where(hit.any(1), s[first], np.nan)
    return out


def build(xyz, opacity, scale_max, path, up, voxel: float = 0.2, min_opacity: float = 0.5,
          min_group: int = 50, grow_steps: int = 1, tube_radius: float = 0.25,
          margin: float = 15.0, max_cells: float = 1e8) -> tuple[np.ndarray, np.ndarray, dict]:
    """margin: the map covers the flight path's bounding box plus this many metres on every side; the voxel
    size is enlarged when that box would need more than max_cells voxels (very large outdoor flights)."""
    path = np.asarray(path, float)
    region = (path.min(0) - margin, path.max(0) + margin)
    while np.prod((region[1] - region[0]) / voxel) > max_cells:
        voxel = round(voxel * 1.25, 3)
    grid, origin = solid_voxels(xyz, opacity, scale_max, voxel, min_opacity, region=region)
    grid = drop_small_groups(grid, min_group)
    grid, closed = close_floor_and_ceiling(grid, origin, voxel, path, up)
    grid = grow(grid, grow_steps)
    tube = tube_mask(grid.shape, origin, voxel, path, tube_radius)
    pts = np.floor((path - origin) / voxel).astype(int)
    blocked_before = np.array([grid[tuple(np.clip(c, 0, np.array(grid.shape) - 1))] or
                               (tube_mask(grid.shape, origin, voxel, p[None], tube_radius) & grid).any()
                               for c, p in zip(pts, path)])
    grid &= ~tube
    H = ray_hits(grid, origin, voxel, path, np.asarray(up, float))
    stats = {
        "voxel_m": voxel, "dims": list(map(int, grid.shape)), "solid_voxels": int(grid.sum()), **closed,
        "path_blocked_pct": round(float(blocked_before.mean() * 100), 1),
        "ray_hit_pct": round(float((~np.isnan(H[:, :16])).mean() * 100), 1),
        "ray_hit_median_m": round(float(np.nanmedian(H[:, :16])), 2) if (~np.isnan(H[:, :16])).any() else None,
        "ceiling_hit_pct": round(float((~np.isnan(H[:, 16])).mean() * 100), 1),
        "floor_hit_pct": round(float((~np.isnan(H[:, 17])).mean() * 100), 1),
    }
    return grid, origin, stats


def encode(grid: np.ndarray, origin: np.ndarray, voxel: float) -> tuple[bytes, dict]:
    """Deflate-compressed bit array + the header the viewer needs."""
    data = zlib.compress(np.packbits(grid.ravel()).tobytes(), 9)
    return data, {"origin": [round(float(x), 4) for x in origin], "voxel": voxel, "dims": list(map(int, grid.shape))}


def decode(data: bytes, head: dict) -> np.ndarray:
    n = int(np.prod(head["dims"]))
    return np.unpackbits(np.frombuffer(zlib.decompress(data), np.uint8))[:n].reshape(head["dims"]).astype(bool)
