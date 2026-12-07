"""Closed-loop flights of a virtual drone inside a Gaussian Splatting scene that comes with collision voxels
(SuperSplat walkable scenes). The drone sees only images rendered from the splats; the voxels are the judge.

usage: python sim_splat.py <scene dir> <out dir> <mode> [K]
  scene dir: scene.ply, grid.npz and scenario.json (from prep_scene.py)
  mode: blind | oracle | da | da_vio | da_tri | da_map | da_vio_map | da_vio_diag | calib
    da      Depth Anything V2 metric-indoor, one fixed scale K
    da_vio  the scale of every image from 30 sparse true depths with 5% noise (as visual-inertial odometry gives)
    da_tri  the scale from points triangulated in the images themselves: corners tracked from image to image
            (Lucas-Kanade) and triangulated with the drone's own motion (its odometry), as a visual-inertial
            odometry does; averaged over time in log space; nothing from the collision grid
    *_map   clearances read from a local 2D obstacle map that accumulates the depth of all images (memory)
    *_diag  da_vio flights that also log, in every image, the scale da_tri would give and the true one (sim.json "diag")
    calib   only measures the scale of the network on 60 random views (median of true / network)
  K: the fixed scale of the metric network (from calib)
  environment: SIM_SAFE_SCALE (safety distance x 1.5 m), VIO_N and VIO_NOISE (points and noise for *_vio),
               TRI_SAFETY (factor on the da_tri scale: < 1 reads obstacles nearer, a safety margin),
               SIM_B_N / SIM_A_N (run only the first N random flights / routes),
               SIM_RECORD_ROUTE (save every image, depth image and decision of that route, for a replay)
"""
import json, math, os, sys, time
from pathlib import Path
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
from PIL import Image

scene, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
K = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
out.mkdir(parents=True, exist_ok=True)
dev = "cuda"
sc = json.load(open(scene / "scenario.json"))
UP = np.array(sc["up"], float)
z = np.load(scene / "grid.npz"); shape = tuple(z["shape"]); grid = np.unpackbits(z["occ"])[:np.prod(shape)].reshape(shape).astype(bool)
go, gv = z["origin"].astype(float), float(z["cell"])
def solid(p):
    i = np.floor((np.asarray(p) - go) / gv).astype(int)
    return bool(((i < 0) | (i >= shape)).any() or grid[tuple(i)])      # outside the grid counts as solid
def ray(p, d, maxd=20.0):
    s = np.arange(gv / 2, maxd, gv / 2); pts = p[None] + d[None] * s[:, None]
    i = np.floor((pts - go) / gv).astype(int); ok = ((i >= 0) & (i < shape)).all(1)
    h = np.ones(len(s), bool); h[ok] = grid[tuple(i[ok].T)]
    return float(s[h.argmax()]) if h.any() else maxd
# horizontal frame (x, z plane for up = -y)
a = np.cross(UP, [0, 0, 1.0]); a /= np.linalg.norm(a); b = np.cross(UP, a)
def hdir(yaw): return math.cos(yaw) * a + math.sin(yaw) * b
def yaw_of(v): v = v - UP * v.dot(UP); return math.atan2(v.dot(b), v.dot(a))

# --- splats
def read_ply(path):
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            l = f.readline().decode().strip()
            p = l.split()
            if p[:2] == ["element", "vertex"]: n = int(p[2])
            if p and p[0] == "property": props.append((p[2], {"float": "<f4", "uchar": "u1", "double": "<f8"}[p[1]]))
            if l == "end_header": break
        return np.fromfile(f, dtype=np.dtype(props), count=n)
v = read_ply(scene / "scene.ply")
names = v.dtype.names
T = lambda cols: torch.tensor(np.stack([v[c] for c in cols], 1), dtype=torch.float32, device=dev)
means = T(["x", "y", "z"]); quats = T(["rot_0", "rot_1", "rot_2", "rot_3"]); scales = torch.exp(T(["scale_0", "scale_1", "scale_2"]))
opac = torch.sigmoid(torch.tensor(v["opacity"], dtype=torch.float32, device=dev))
rest = sorted([c for c in names if c.startswith("f_rest_")], key=lambda c: int(c.split("_")[-1]))
nrest = len(rest) // 3
shd = {0: 0, 3: 1, 8: 2, 15: 3}[nrest]
dc = T(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :]
colors = torch.cat([dc, T(rest).reshape(-1, 3, nrest).transpose(1, 2)], 1) if nrest else dc
del v
from gsplat import rasterization
W, H, FOV = 256, 192, 90.0; FX = (W / 2) / math.tan(math.radians(FOV) / 2)
Kmat = torch.tensor([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
def cam_axes(yaw):
    f = hdir(yaw); r = np.cross(f, UP); r /= np.linalg.norm(r); u = np.cross(r, f); return f, r, u
def render(p, yaw):
    f, r, u = cam_axes(yaw)
    R = np.stack([r, -u, f]); t = -R @ p                      # OpenCV camera: x right, y down, z forward
    vm = np.eye(4); vm[:3, :3] = R; vm[:3, 3] = t
    with torch.no_grad():
        img, _, _ = rasterization(means, quats, scales, opac, colors, torch.tensor(vm, dtype=torch.float32, device=dev)[None], Kmat, W, H,
                                  sh_degree=shd, near_plane=0.05)
    return (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

if mode.startswith("da") or mode == "calib":
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    proc = AutoImageProcessor.from_pretrained(name); net = AutoModelForDepthEstimation.from_pretrained(name).to(dev).eval()
def da_raw(rgb):
    x = proc(images=Image.fromarray(rgb), return_tensors="pt").to(dev)
    with torch.no_grad():
        d = net(**x).predicted_depth
    return torch.nn.functional.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
def true_depth_px(p, yaw, rows, cols):
    f, r, u = cam_axes(yaw); out_ = []
    for row, col in zip(rows, cols):
        d = f + (col + .5 - W / 2) / FX * r - (row + .5 - H / 2) / FX * u; n = np.linalg.norm(d)
        out_.append(ray(p, d / n) / n)                        # z-depth
    return np.array(out_)
rng_v = np.random.default_rng(3)
SCALES = []
def depth_da(rgb, p, yaw):
    d = da_raw(rgb)
    if "vio" in mode:                                         # 30 sparse landmarks with known depth (+-5% noise)
        n_pts, noise = int(os.environ.get("VIO_N", "30")), float(os.environ.get("VIO_NOISE", "0.05"))
        rows = rng_v.integers(int(H * .2), int(H * .8), n_pts); cols = rng_v.integers(0, W, n_pts)
        tru = true_depth_px(p, yaw, rows, cols) * rng_v.normal(1, noise, n_pts)
        ok = tru < 15
        s = float(np.median(tru[ok] / np.maximum(d[rows, cols][ok], 1e-3))) if ok.sum() >= 3 else K
        if "diag" in mode:                                    # log what triangulation would give, against the truth
            PIX.clear(); st = tri_scale(rgb, p, yaw, d)
            if PIX:
                vv = np.array([x[0] for x in PIX]); uu = np.array([x[1] for x in PIX]); zt = np.array([x[2] for x in PIX])
                ztrue = true_depth_px(p, yaw, vv, uu)
                DIAG2.append([float(np.median(np.abs(np.log(zt / ztrue)))), float(np.median(np.abs(np.log(d[vv, uu] * np.median(ztrue / d[vv, uu]) / ztrue)))),
                              float(np.median(ztrue / d[vv, uu])), len(PIX)])
            r2 = rng_v.integers(int(H * .2), int(H * .8), 60); c2 = rng_v.integers(0, W, 60)
            t2 = true_depth_px(p, yaw, r2, c2); o2 = t2 < 15
            DIAG.append([st, float(np.median(t2[o2] / np.maximum(d[r2, c2][o2], 1e-3))) if o2.sum() >= 5 else None,
                         TRI["pts"][-1] if st is not None else 0])
    elif "tri" in mode:
        s_new = tri_scale(rgb, p, yaw, d)
        if s_new is not None and TRI["log"] is not None and abs(math.log(s_new) - TRI["log"]) > math.log(2.0):
            TRI["jump"] = TRI.get("jump", 0) + 1                             # a jump of more than 2x needs two images in a row
            if TRI["jump"] < 2: s_new = None
        elif s_new is not None:
            TRI["jump"] = 0
        if s_new is not None:
            TRI["log"] = math.log(s_new) if TRI["log"] is None else 0.3 * TRI["log"] + 0.7 * math.log(s_new)
        TRI["frames"] += 1; TRI["ok"] += s_new is not None
        s = (K if TRI["log"] is None else math.exp(TRI["log"])) * float(os.environ.get("TRI_SAFETY", "1.0"))
    else:
        s = K
    SCALES.append(s)
    return d * s
import cv2
TRI = {"log": None, "frames": 0, "ok": 0, "pts": []}
DIAG = []; DIAG2 = []
Kcv = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]])
def world_to_cam(p, yaw):
    f, r, u = cam_axes(yaw); R = np.stack([r, -u, f]); return R, -R @ p
TRI_PIX = os.environ.get("TRI_PIX", "point")
def dpx(d, u, v):
    """The network's depth at a feature: the pixel itself, or the farthest of its 5x5 neighbourhood ('far')
    (features sit on edges, where the network blends the near and the far side)."""
    if TRI_PIX == "far":
        return float(np.percentile(d[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3], 80))
    return float(d[v, u])
PIX = []
def tri_scale(rgb, p, yaw, d):
    """Metric depth of tracked image features against the network, as the front end of a visual-inertial odometry
    gives it. Corners are tracked from image to image with pyramidal Lucas-Kanade (kept only if the backward track
    returns within 0.5 px); a track seen from two positions at least 0.4 m apart, with at least 3 deg of parallax,
    is triangulated with the drone's own motion and keeps its 3D point, so it still gives depth while the drone only
    turns. Returns the median true / network ratio over the tracks with a 3D point in this image, or None."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    R1, t1 = world_to_cam(p, yaw); T = TRI
    if T["prev"] is not None and len(T["uv"]):
        p0 = T["uv"].astype(np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(T["prev"], gray, p0, None, winSize=(21, 21), maxLevel=3)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, T["prev"], p1, None, winSize=(21, 21), maxLevel=3)
        good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 0.5)
        uv = p1[:, 0].astype(np.float64)
        good &= (uv[:, 0] >= 2) & (uv[:, 0] < W - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < H - 2)
        for k in ("uv", "a_uv", "a_p", "a_R", "a_t", "X"):
            T[k] = T[k][good] if k != "uv" else uv[good]
    # triangulate tracks with enough baseline from their first observation (refresh their 3D point)
    if len(T["uv"]):
        base = np.linalg.norm(T["a_p"] - p, axis=1)
        for i in np.nonzero(base >= 0.4)[0]:
            P1 = Kcv @ np.hstack([R1, t1[:, None]]); P2 = Kcv @ np.hstack([T["a_R"][i], T["a_t"][i][:, None]])
            Xh = cv2.triangulatePoints(P1, P2, T["uv"][i].reshape(2, 1), T["a_uv"][i].reshape(2, 1)); X = Xh[:3, 0] / Xh[3, 0]
            c1, c2 = X - p, X - T["a_p"][i]
            ang = math.degrees(math.acos(np.clip(c1.dot(c2) / (np.linalg.norm(c1) * np.linalg.norm(c2) + 1e-9), -1, 1)))
            if ang >= 3.0 and (R1 @ X + t1)[2] > 0.3:
                T["X"][i] = X
    ratios = []
    # bank the 3D points of tracks (with a 7x7 patch); a banked point is used in any later image where it projects
    # and its patch still looks the same (normalised correlation > 0.8): the drone may have turned and lost the track
    if len(T["uv"]):
        has = ~np.isnan(T["X"][:, 0])
        for i in np.nonzero(has)[0]:
            u, v = int(round(T["uv"][i][0])), int(round(T["uv"][i][1]))
            if 3 <= u < W - 4 and 3 <= v < H - 4:
                T["bank"].append((T["X"][i].copy(), gray[v - 3:v + 4, u - 3:u + 4].astype(np.float32)))
        T["bank"] = T["bank"][-1500:]
    if T["bank"]:
        Xs = np.array([x for x, _ in T["bank"]]); c = Xs @ R1.T + t1; q = c @ Kcv.T; uvp = q[:, :2] / np.maximum(q[:, 2:3], 1e-6)
        vis = (c[:, 2] > 0.3) & (c[:, 2] < 15) & (uvp[:, 0] >= 3.5) & (uvp[:, 0] < W - 4.5) & (uvp[:, 1] >= 3.5) & (uvp[:, 1] < H - 4.5)
        seen = set()
        for i in np.nonzero(vis)[0][::-1]:                                  # newest first, one per pixel
            u, v = int(round(uvp[i, 0])), int(round(uvp[i, 1]))
            if (u // 4, v // 4) in seen: continue
            a_ = T["bank"][i][1]; b_ = gray[v - 3:v + 4, u - 3:u + 4].astype(np.float32)
            a0, b0 = a_ - a_.mean(), b_ - b_.mean(); den = math.sqrt(float((a0 * a0).sum() * (b0 * b0).sum())) + 1e-6
            if float((a0 * b0).sum()) / den < 0.9: continue
            seen.add((u // 4, v // 4))
            ratios.append(c[i, 2] / max(dpx(d, u, v), 1e-3))
            if "diag" in mode: PIX.append((v, u, c[i, 2]))
            if len(ratios) >= 60: break
    # new corners where tracks are few
    if len(T["uv"]) < 150:
        mask = np.full(gray.shape, 255, np.uint8)
        for u, v in T["uv"].astype(int): cv2.circle(mask, (int(u), int(v)), 8, 0, -1)
        c = cv2.goodFeaturesToTrack(gray, 200 - len(T["uv"]), 0.01, 8, mask=mask)
        if c is not None:
            c = c[:, 0].astype(np.float64); n = len(c)
            T["uv"] = np.vstack([T["uv"], c]) if len(T["uv"]) else c
            T["a_uv"] = np.vstack([T["a_uv"], c]) if len(T["a_uv"]) else c.copy()
            T["a_p"] = np.vstack([T["a_p"], np.repeat(p[None], n, 0)]) if len(T["a_p"]) else np.repeat(p[None], n, 0)
            T["a_R"] = np.concatenate([T["a_R"], np.repeat(R1[None], n, 0)]) if len(T["a_R"]) else np.repeat(R1[None], n, 0)
            T["a_t"] = np.vstack([T["a_t"], np.repeat(t1[None], n, 0)]) if len(T["a_t"]) else np.repeat(t1[None], n, 0)
            T["X"] = np.vstack([T["X"], np.full((n, 3), np.nan)]) if len(T["X"]) else np.full((n, 3), np.nan)
    T["prev"] = gray
    if len(ratios) < 8:
        return None
    lr = np.log(ratios); med = float(np.median(lr))
    if float(np.median(np.abs(lr - med))) > 0.2:                         # the points disagree: no scale this time
        return None
    TRI["pts"].append(len(ratios))
    return float(math.exp(med))

def tri_reset():
    TRI.update(prev=None, log=None, jump=0, uv=np.zeros((0, 2)), a_uv=np.zeros((0, 2)), a_p=np.zeros((0, 3)),
               a_R=np.zeros((0, 3, 3)), a_t=np.zeros((0, 3)), X=np.zeros((0, 3)), bank=[])

def depth_oracle(p, yaw):
    dd = np.full((H, W), 20.0)
    rows = np.arange(int(H * .35), int(H * .75), 8); cols = np.arange(4, W, 8)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    t = true_depth_px(p, yaw, rr.ravel(), cc.ravel()).reshape(rr.shape)
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            dd[row:row + 8, col - 4:col + 4] = t[i, j]
    return dd

SECTORS = 9; HALF = math.radians(FOV / 2)
sec_ang = [math.atan(((k + 0.5) / SECTORS * W - W / 2) / FX) for k in range(SECTORS)]
ROWS = slice(int(H * 0.40), int(H * 0.60))
def clearances(depth):
    band = depth[ROWS]
    return [float(np.percentile(band[:, int(k * W / SECTORS):int((k + 1) * W / SECTORS)], 5)) for k in range(SECTORS)]

# --- memory: a 2D log-odds obstacle map at flight height, filled from the horizon band of every depth image
MC = 0.1
class Memory:
    def __init__(self): self.L = {}
    def update(self, p, yaw, depth):
        f, r, u = cam_axes(yaw); band = depth[ROWS]
        for col in range(2, W, 4):
            dz = float(np.percentile(band[:, col - 2:col + 2], 10))
            ang = math.atan((col - W / 2) / FX); dirn = math.cos(ang) * f + math.sin(ang) * r
            dist = dz / math.cos(ang)
            for s in np.arange(0.2, min(dist, 6.0) - 0.15, MC):        # seen free
                c = self.key(p + dirn * s); self.L[c] = max(self.L.get(c, 0.0) - 0.4, -2.0)
            if dist < 6.0:                                            # seen an obstacle
                c = self.key(p + dirn * dist); self.L[c] = min(self.L.get(c, 0.0) + 2.0, 4.0)
    def key(self, q): return (int(math.floor(q.dot(a) / MC)), int(math.floor(q.dot(b) / MC)))
    def clear(self, p, yaw, ang, maxd=6.0):
        dirn = hdir(yaw + ang)
        for s in np.arange(0.1, maxd, MC / 2):
            if self.L.get(self.key(p + dirn * s), 0.0) > 1.5: return float(s * math.cos(ang))
        return maxd
MEM = Memory()

STEP, SAFE, STOP, MAXTURN, REACH = 0.25, 1.5 * float(os.environ.get("SIM_SAFE_SCALE", "1")), 0.6, math.radians(25), 1.0
LAST = {"turn": 0.0, "fwd": True}
FRAMES = {"n": 0}
REC = {"dir": None, "log": []}
def fly(p, yaw, route, max_steps, frames_dir=None):
    wp, steps, collisions, inside_m, traj = 0, 0, 0, 0.0, [p.tolist()]
    in_collision, prev_pick, commit, stall = False, yaw, 0, 0
    LAST["turn"], LAST["fwd"] = 0.0, True; MEM.L = {}; tri_reset()
    while wp < len(route) and steps < max_steps:
        steps += 1
        h = route[wp] - p; h_flat = h - UP * h.dot(UP)
        if np.linalg.norm(h_flat) < REACH:
            wp += 1; continue
        goal = (yaw_of(h_flat) - yaw + math.pi) % (2 * math.pi) - math.pi
        rgb = render(p, yaw) if mode != "oracle" or frames_dir is not None else None
        clr = None
        if mode == "blind":
            turn, go_fwd = max(-MAXTURN, min(MAXTURN, goal)), True
        else:
            depth = depth_da(rgb, p, yaw) if mode.startswith("da") else depth_oracle(p, yaw)
            if mode.endswith("_map"):
                MEM.update(p, yaw, depth); now = clearances(depth)
                clr = [min(cn, MEM.clear(p, yaw, sa)) for cn, sa in zip(now, sec_ang)]   # memory adds what is out of view or flickers
            else:
                clr = clearances(depth)
            if commit > 0:
                commit -= 1; target = prev_pick - yaw
            elif abs(goal) > HALF and min(clr) >= SAFE:
                target = goal
            else:
                g = max(-HALF, min(HALF, goal))
                cost = [abs(sa - g) + 0.3 * abs(sa - (prev_pick - yaw)) + (0 if c >= SAFE else 5.0 + (SAFE - c)) for sa, c in zip(sec_ang, clr)]
                k = int(np.argmin(cost)); target = sec_ang[k]
                if clr[k] < SAFE:
                    target = MAXTURN * (1 if np.argmax(clr) >= SECTORS // 2 else -1) * 2
            target = (target + math.pi) % (2 * math.pi) - math.pi
            turn = max(-MAXTURN, min(MAXTURN, target)); prev_pick = yaw + target
            mid = SECTORS // 2
            go_fwd = abs(target) < math.radians(35) and min(clr[mid - 1:mid + 2]) >= STOP
            stall = 0 if go_fwd else stall + 1
            if stall > 12:
                prev_pick = yaw + math.pi; commit = 12; stall = 0
            if not go_fwd and LAST["turn"] * turn < 0 and not LAST["fwd"] and commit == 0:
                prev_pick = yaw + math.copysign(math.pi / 2, LAST["turn"]); commit = 6
                turn = math.copysign(MAXTURN, LAST["turn"])
            LAST["turn"], LAST["fwd"] = turn, go_fwd
        if REC["dir"] is not None:                                  # recording for the replay page
            n = len(REC["log"])
            Image.fromarray(rgb).save(REC["dir"] / f"rgb_{n:05d}.jpg", quality=88)
            if mode != "blind":
                dv = np.clip(depth / 8.0, 0, 1)                         # 0-8 m: near = warm, far = cool
                col = np.stack([255 * (1 - dv) ** 0.8, 255 * (1 - np.abs(dv - 0.45) * 1.8).clip(0, 1), 255 * dv ** 0.8], -1).astype(np.uint8)
                Image.fromarray(col).save(REC["dir"] / f"depth_{n:05d}.jpg", quality=88)
            REC["log"].append({"pos": [round(float(x), 3) for x in p], "yaw": round(float(yaw), 4), "turn": round(float(turn), 4),
                               "fwd": bool(go_fwd), "wp": int(wp), "clear": None if clr is None else [round(c, 2) for c in clr],
                               "scale": round(SCALES[-1], 3) if SCALES and mode.startswith("da") else None})
        yaw += turn
        if go_fwd:
            q = p + hdir(yaw) * STEP
            hit = solid(q) or ray(p, hdir(yaw), STEP) < STEP
            if hit and not in_collision: collisions += 1
            if hit: inside_m += STEP
            in_collision = hit
            if not hit or mode == "blind": p = q
        traj.append(p.tolist())
        if frames_dir is not None and rgb is not None and steps % 2 == 0:
            Image.fromarray(rgb).save(frames_dir / f"{FRAMES['n']:05d}.jpg", quality=85); FRAMES["n"] += 1
    return dict(wp=wp, steps=steps, collisions=collisions, inside_m=inside_m, traj=traj)

t0 = time.time()
if mode == "calib":
    rng = np.random.default_rng(11); ratios = []; ex = []
    for t in range(60):
        s = sc["starts"][t % 40]; p = np.array(s[:3]); yaw = float(rng.uniform(-math.pi, math.pi))
        rgb = render(p, yaw); d = da_raw(rgb)
        rows = rng.integers(int(H * .3), int(H * .7), 40); cols = rng.integers(0, W, 40)
        tru = true_depth_px(p, yaw, rows, cols); ok = tru < 15
        ratios += list(tru[ok] / np.maximum(d[rows, cols][ok], 1e-3))
        ex.append(float(np.median(tru[ok] / np.maximum(d[rows, cols][ok], 1e-3))) if ok.any() else None)
        if t < 6: Image.fromarray(rgb).save(out / f"view_{t}.jpg")
    res = {"scale_median": float(np.median(ratios)), "per_view_p10_p50_p90": [float(np.percentile([e for e in ex if e], q)) for q in (10, 50, 90)]}
    print(json.dumps(res)); json.dump(res, open(out / "calib.json", "w")); sys.exit()

B = []
for t, s in enumerate(sc["starts"][:int(os.environ.get("SIM_B_N", "40"))]):
    p0 = np.array(s[:3]); y0 = s[3]
    r = fly(p0, y0, [p0 + hdir(y0) * 10.0], 60)
    B.append({"collisions": r["collisions"], "inside_m": r["inside_m"], "moved_m": float(np.linalg.norm(np.array(r["traj"][-1]) - p0)), "traj": r["traj"]})
print(f"B: with collision {sum(x['collisions'] > 0 for x in B)}/{len(B)}, collisions {sum(x['collisions'] for x in B)}", flush=True)
A = []
(out / "frames").mkdir(exist_ok=True)
for j, rt in enumerate(sc["routes"][:int(os.environ.get("SIM_A_N", "99"))]):
    p0 = np.array(rt["start"]); wps = [np.array(w) for w in rt["waypoints"]]
    rec = os.environ.get("SIM_RECORD_ROUTE")
    if rec is not None and int(rec) == j:
        REC["dir"] = out / f"record_route{j}"; REC["dir"].mkdir(exist_ok=True); REC["log"] = []
    r = fly(p0, yaw_of(wps[0] - p0), wps, 500, out / "frames" if j == 0 else None)
    if REC["dir"] is not None:
        json.dump({"route": j, "waypoints": [w.tolist() for w in wps], "steps": REC["log"], "sectors_deg": [round(math.degrees(a), 2) for a in sec_ang],
                   "safe": SAFE, "stop": STOP, "fov": FOV, "reached": r["wp"], "collisions": r["collisions"]}, open(REC["dir"] / "record.json", "w"))
        REC["dir"] = None
    A.append({"reached": r["wp"], "of": len(wps), "steps": r["steps"], "collisions": r["collisions"], "traj": r["traj"]})
    print(f"A route {j}: {r['wp']}/{len(wps)} waypoints, {r['steps']} steps, {r['collisions']} collisions", flush=True)
res = {"mode": mode, "K": K, "B_with_collision": int(sum(x["collisions"] > 0 for x in B)), "B_collisions": int(sum(x["collisions"] for x in B)),
       "B_inside_m": float(sum(x["inside_m"] for x in B)), "B_median_moved_m": float(np.median([x["moved_m"] for x in B])),
       "A_reached": int(sum(x["reached"] for x in A)), "A_waypoints": int(sum(x["of"] for x in A)), "A_routes_done": int(sum(x["reached"] == x["of"] for x in A)),
       "A_collisions": int(sum(x["collisions"] for x in A)), "scale_p10_p50_p90": [float(np.percentile(SCALES, q)) for q in (10, 50, 90)] if SCALES else None,
       "minutes": round((time.time() - t0) / 60, 1),
       "tri_frames_with_scale": round(TRI["ok"] / TRI["frames"], 3) if TRI["frames"] else None,
       "tri_points_median": float(np.median(TRI["pts"])) if TRI["pts"] else None}
json.dump({"result": res, "A": A, "B": B, "diag": DIAG, "diag2": DIAG2}, open(out / "sim.json", "w"))
print(json.dumps(res))
