import json
import numpy as np
from drone360 import supersplat_voxels as sv


def write(path, occ, res, lo, depth):
    """Minimal writer (test only): breadth-first octree as in the spec."""
    nb = np.array(occ.shape) // 4
    def block_word(bx, by, bz):
        b = occ[4*bx:4*bx+4, 4*by:4*by+4, 4*bz:4*bz+4]
        if not b.any(): return None
        if b.all(): return ('S',)
        m = 0
        for bit in range(64):
            if b[bit & 3, (bit >> 2) & 3, (bit >> 4) & 3]: m |= 1 << bit
        return ('M', m)
    def build(d, bx, by, bz):
        size = 1 << (depth - d)
        if d == depth:
            if bx >= nb[0] or by >= nb[1] or bz >= nb[2]: return None
            return block_word(bx, by, bz)
        half = size >> 1
        kids = []
        for o in range(8):
            c = build(d+1, bx+(o&1)*half, by+((o>>1)&1)*half, bz+((o>>2)&1)*half)
            kids.append(c)
        if all(k is None for k in kids): return None
        if all(k == ('S',) for k in kids): return ('S',)
        return ('I', kids)
    root = build(0, 0, 0, 0)
    nodes, leaf = [], []
    queue = [root]; nodes.append(None)
    pos = [0]
    qi = 0
    while qi < len(queue):
        n = queue[qi]; idx = pos[qi]; qi += 1
        if n[0] == 'S': nodes[idx] = 0xFF000000
        elif n[0] == 'M':
            nodes[idx] = len(leaf) // 2
            leaf += [n[1] & 0xFFFFFFFF, n[1] >> 32]
        else:
            mask = 0; first = len(nodes)
            for o, k in enumerate(n[1]):
                if k is not None:
                    mask |= 1 << o; queue.append(k); pos.append(len(nodes)); nodes.append(None)
            nodes[idx] = (mask << 24) | first
    hi = (np.array(lo) + np.array(occ.shape) * res).tolist()
    meta = {"version": "1.1", "gridBounds": {"min": list(lo), "max": hi}, "voxelResolution": res,
            "leafSize": 4, "treeDepth": depth, "nodeCount": len(nodes), "leafDataCount": len(leaf)}
    path.write_text(json.dumps(meta))
    np.array(nodes + leaf, "<u4").tofile(str(path).replace(".voxel.json", ".voxel.bin"))


def room(n=24):
    occ = np.zeros((n, n, 12), bool)
    occ[0, :, :] = occ[-1, :, :] = occ[:, 0, :] = occ[:, -1, :] = True
    occ[:, :, 0] = True
    occ[8:16, 8:16, :] = True   # a pillar, whole 4x4 blocks -> solid leaves
    occ[3, 5, 6] = True         # a single voxel -> mixed leaf
    return occ


def test_roundtrip_full(tmp_path):
    occ = room()
    p = tmp_path / "s.voxel.json"
    write(p, occ, 0.05, [-1.0, 0.0, 2.0], depth=3)
    got, origin, cell, frame = sv.read(p)
    assert frame == 'playcanvas'
    assert cell == 0.05 and np.allclose(origin, [-1, 0, 2])
    assert np.array_equal(got, occ)


def test_per_block(tmp_path):
    occ = room()
    p = tmp_path / "s.voxel.json"
    write(p, occ, 0.05, [0, 0, 0], depth=3)
    got, _, cell, _ = sv.read(p, per_block=True)
    exp = occ.reshape(6, 4, 6, 4, 3, 4).any(axis=(1, 3, 5))
    assert cell == 0.2 and np.array_equal(got, exp)


def test_ply_frame():
    occ = np.zeros((4, 8, 4), bool); occ[0, 0, 1] = True
    o2, org2, c = sv.to_ply_frame(occ, np.array([1.0, 2.0, 3.0]), 0.5)
    assert o2[3, 7, 1] and np.allclose(org2, [-3, -6, 3])
    # world centre of the voxel flips sign in x and y
    before = np.array([1, 2, 3]) + (np.array([0, 0, 1]) + .5) * .5
    after = org2 + (np.array([3, 7, 1]) + .5) * .5
    assert np.allclose(after, [-before[0], -before[1], before[2]])


def test_region(tmp_path):
    occ = room()
    p = tmp_path / "s.voxel.json"
    write(p, occ, 0.05, [0, 0, 0], depth=3)
    got, origin, cell, _ = sv.read(p, region=([0.25, 0.2, 0.0], [0.8, 0.6, 0.4]))
    # snapped to blocks of 0.2: x 0.2..0.8, y 0.2..0.6, z 0..0.4
    assert np.allclose(origin, [0.2, 0.2, 0.0])
    assert np.array_equal(got, occ[4:16, 4:12, 0:8])
