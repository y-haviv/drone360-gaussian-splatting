"""Prepare a SuperSplat walkable scene for sim_splat.py: the collision grid in the frame of the splats (grid.npz),
the flight height, 40 random starts (test B) and 6 routes planned through free space (test A) (scenario.json).

usage: python prep_scene.py <scene dir> [height above the floor, default 1.2]
The scene dir holds scene.ply (from the SuperSplat files with splat-transform) and scene.voxel.json/.bin."""
import sys, json, heapq, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from drone360 import supersplat_voxels as sv
base = sys.argv[1]; hfly_above = float(sys.argv[2]) if len(sys.argv) > 2 else 1.2
occ, org, cell, frame = sv.read(base + '/scene.voxel.json')
if frame == 'playcanvas':
    occ, org, cell = sv.to_ply_frame(occ, org, cell)
UP = np.array([0.0, -1.0, 0.0])
np.savez_compressed(base + '/grid.npz', occ=np.packbits(occ, axis=None), shape=occ.shape, origin=org, cell=cell)
# height axis: h = -y. floor = lowest height where the footprint opens up
ny = occ.shape[1]
hs = -(org[1] + (np.arange(ny) + 0.5) * cell)            # height of each y index
frac = occ.mean(axis=(0, 2))
order = np.argsort(hs)
floor_h = None
for k in order:                                           # from the bottom up: first level that is < 80% solid
    if frac[k] < 0.8: floor_h = hs[k]; break
H = floor_h + hfly_above
# drone body: free between H-0.25 and H+0.25
ks = [k for k in range(ny) if H - 0.25 <= hs[k] <= H + 0.25]
free2 = ~occ[:, ks, :].any(axis=1)                        # (x, z)
# clearance: distance to the nearest solid cell in 2D (brute-force dilation)
def dilate(m, r):
    out = m.copy(); rr = int(round(r / cell))
    for dx in range(-rr, rr + 1):
        for dz in range(-rr, rr + 1):
            if dx * dx + dz * dz <= rr * rr:
                out |= np.roll(np.roll(m, dx, 0), dz, 1)
    return out
safe = ~dilate(~free2, 0.6)                               # 0.6 m from any obstacle
# keep the largest connected free region (the inside)
lab = np.zeros(safe.shape, int); best, bestn, cur = 0, 0, 0
for s in zip(*np.nonzero(safe)):
    if lab[s]: continue
    cur += 1; st = [s]; lab[s] = cur; n = 0
    while st:
        i, j = st.pop(); n += 1
        for a, b in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
            if 0 <= a < safe.shape[0] and 0 <= b < safe.shape[1] and safe[a, b] and not lab[a, b]:
                lab[a, b] = cur; st.append((a, b))
    if n > bestn: best, bestn = cur, n
region = lab == best
print('floor', round(floor_h, 2), 'flight height', round(H, 2), 'free area m2', round(region.sum() * cell * cell, 1))
def world(i, j): return [float(org[0] + (i + .5) * cell), float(-H), float(org[2] + (j + .5) * cell)]
cells = np.argwhere(region)
rng = np.random.default_rng(7)
starts = [world(*cells[rng.integers(len(cells))]) + [float(rng.uniform(-math.pi, math.pi))] for _ in range(40)]
# routes: A* on the safe region between random pairs at least 12 m apart, waypoints every 3 m
def astar(a, b):
    a, b = tuple(a), tuple(b); g = {a: 0.0}; prev = {}; pq = [(0.0, a)]
    nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while pq:
        _, u = heapq.heappop(pq)
        if u == b: break
        for di, dj, c in nb:
            v = (u[0] + di, u[1] + dj)
            if 0 <= v[0] < region.shape[0] and 0 <= v[1] < region.shape[1] and region[v]:
                ng = g[u] + c
                if ng < g.get(v, 1e18):
                    g[v] = ng; prev[v] = u; heapq.heappush(pq, (ng + math.hypot(v[0]-b[0], v[1]-b[1]), v))
    if b not in prev: return None
    path = [b]
    while path[-1] != a: path.append(prev[path[-1]])
    return path[::-1]
routes = []
tries = 0
while len(routes) < 6 and tries < 200:
    tries += 1
    a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
    if np.hypot(*(a - b)) * cell < 12: continue
    p = astar(a, b)
    if p is None: continue
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(p), axis=0).T))] * cell
    if L[-1] < 15: continue
    marks = np.arange(3.0, L[-1], 3.0)
    wps = [world(*p[int(np.searchsorted(L, m))]) for m in marks] + [world(*p[-1])]
    routes.append({"start": world(*p[0]), "waypoints": wps, "length_m": float(L[-1])})
print('routes', [round(r['length_m'], 1) for r in routes])
json.dump({"up": UP.tolist(), "floor_h": float(floor_h), "flight_h": float(H), "y_fly": float(-H), "starts": starts, "routes": routes},
          open(base + '/scenario.json', 'w'), indent=1)
from PIL import Image
img = np.zeros(region.shape + (3,), np.uint8); img[free2] = 200; img[region] = 255
for r in routes:
    for w in [r['start']] + r['waypoints']:
        i = int((w[0] - org[0]) / cell); j = int((w[2] - org[2]) / cell); img[max(i-3,0):i+3, max(j-3,0):j+3] = [255, 0, 0]
for s in starts:
    i = int((s[0] - org[0]) / cell); j = int((s[2] - org[2]) / cell); img[max(i-2,0):i+2, max(j-2,0):j+2] = [0, 0, 255]
Image.fromarray(img.transpose(1, 0, 2)).save(base + '/scenario.png')
