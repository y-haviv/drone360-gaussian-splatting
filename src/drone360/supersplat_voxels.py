"""Read SuperSplat voxel collision files (.voxel.json + .voxel.bin, format 1.x).

The format is a sparse voxel octree written by splat-transform. Leaves are
4x4x4 blocks of voxels; a block is either fully solid or holds a 64-bit mask.
Bounds are in the PlayCanvas engine frame in version 1.1, which differs from
the source PLY frame by a 180 degree rotation about Z (x -> -x, y -> -y);
version 1.0 files use the PLY frame.
"""
import json
from pathlib import Path

import numpy as np

SOLID = 0xFF000000


def _load(json_path):
    json_path = Path(json_path)
    meta = json.loads(json_path.read_text())
    major = int(str(meta["version"]).split(".")[0])
    if major > 1:
        raise ValueError(f"unsupported voxel format version {meta['version']}")
    bin_path = json_path.with_name(json_path.name.replace(".voxel.json", ".voxel.bin"))
    raw = np.fromfile(bin_path, dtype="<u4") if bin_path.stat().st_size else np.zeros(0, "<u4")
    n = int(meta["nodeCount"])
    nodes, leaf = raw[:n], raw[n:n + int(meta["leafDataCount"])]
    return meta, nodes, leaf


def _blocks(meta, nodes, blo=None, bhi=None):
    """Yield (bx, by, bz, word) for every non-empty leaf block or solid node.

    A solid node above leaf depth covers 2^(depth left) blocks per axis; it is
    yielded with its size in blocks as a fifth item.
    """
    depth = int(meta["treeDepth"])
    if len(nodes) == 0:
        return
    stack = [(0, 0, 0, 0, 0)]  # node index, depth, bx, by, bz (block coords of corner)
    while stack:
        i, d, bx, by, bz = stack.pop()
        w = int(nodes[i])
        size = 1 << (depth - d)
        if blo is not None and (bx >= bhi[0] or by >= bhi[1] or bz >= bhi[2]
                                or bx + size <= blo[0] or by + size <= blo[1] or bz + size <= blo[2]):
            continue
        if w == SOLID or d == depth:
            yield bx, by, bz, w, size
            continue
        mask, first = w >> 24, w & 0xFFFFFF
        half = size >> 1
        k = 0
        for oct in range(8):
            if mask & (1 << oct):
                stack.append((first + k, d + 1,
                              bx + (oct & 1) * half,
                              by + ((oct >> 1) & 1) * half,
                              bz + ((oct >> 2) & 1) * half))
                k += 1


def read(json_path, per_block=False, region=None):
    """Return (occ, origin, cell, frame).

    occ[ix, iy, iz] is True where space is solid. With per_block=True the grid
    has one cell per 4x4x4 block (solid if any voxel in it is solid).
    region=(lo, hi) in world units crops the grid (snapped to whole blocks);
    needed for scenes whose grid spans far-away floaters.
    frame is "ply" for format 1.0 and "playcanvas" for 1.1.
    """
    meta, nodes, leaf = _load(json_path)
    res = float(meta["voxelResolution"])
    lo = np.array(meta["gridBounds"]["min"], float)
    hi = np.array(meta["gridBounds"]["max"], float)
    nb = np.rint((hi - lo) / (4 * res)).astype(int)
    blo, bhi = np.zeros(3, int), nb.copy()
    if region is not None:
        rlo, rhi = (np.asarray(r, float) for r in region)
        blo = np.clip(np.floor((rlo - lo) / (4 * res)).astype(int), 0, nb)
        bhi = np.clip(np.ceil((rhi - lo) / (4 * res)).astype(int), 0, nb)
    shape = bhi - blo
    occ = np.zeros(shape if per_block else shape * 4, bool)
    bits = np.arange(64)
    ubits = bits.astype(np.uint64)
    lx, ly, lz = bits & 3, (bits >> 2) & 3, (bits >> 4) & 3
    for bx, by, bz, w, size in _blocks(meta, nodes, blo, bhi):
        if w == SOLID:
            a = np.maximum([bx, by, bz], blo) - blo
            b = np.minimum([bx + size, by + size, bz + size], bhi) - blo
            if per_block:
                occ[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = True
            else:
                occ[4 * a[0]:4 * b[0], 4 * a[1]:4 * b[1], 4 * a[2]:4 * b[2]] = True
            continue
        x, y, z = bx - blo[0], by - blo[1], bz - blo[2]
        if per_block:
            occ[x, y, z] = True
            continue
        j = w & 0xFFFFFF
        m = np.uint64(int(leaf[2 * j]) | (int(leaf[2 * j + 1]) << 32))
        on = ((m >> ubits) & np.uint64(1)).astype(bool)
        occ[4 * x + lx[on], 4 * y + ly[on], 4 * z + lz[on]] = True
    cell = res * (4 if per_block else 1)
    origin = lo + blo * 4 * res
    frame = "ply" if str(meta["version"]).startswith("1.0") else "playcanvas"
    return occ, origin, cell, frame


def to_ply_frame(occ, origin, cell):
    """Rotate a PlayCanvas-frame grid 180 degrees about Z into the PLY frame."""
    occ2 = occ[::-1, ::-1, :]
    far = origin + np.array(occ.shape) * cell
    origin2 = np.array([-far[0], -far[1], origin[2]])
    return occ2, origin2, cell
