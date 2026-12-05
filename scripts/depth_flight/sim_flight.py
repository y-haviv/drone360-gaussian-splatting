"""Closed-loop test: a simulated drone flies inside the trained model and steers only by Depth Anything V2 run on
the images it renders from the model. The collision map (solid voxels) is the judge: it counts collisions, it is
never shown to the controller (except in mode 'oracle', the upper bound, which steers by the map's own depth).

usage: python sim_flight.py <run dir> <collision web dir> <repo src> <out dir> <da|blind|oracle> [offset_m] [scale|floor]
Test A (navigation): a route along the flown path, waypoints every 8 m shifted sideways by up to offset_m
(alternating, kept 2 m clear of obstacles), reached within 2 m, as a GPS route would give.
Test B (safety): 40 short flights from random points of the path in random directions, the goal 15 m ahead.
scale: the fixed factor for the metric depth network (0.42, calibrated on the path); 'floor' rescales every image
with the height above the floor instead (tried, unstable)."""
import json, math, os, sys
from pathlib import Path
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
from PIL import Image

rd, cw, src, out, mode = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], Path(sys.argv[4]).resolve(), sys.argv[5]
OFF = float(sys.argv[6]) if len(sys.argv) > 6 else 1.8
FLOOR_SCALE = len(sys.argv) > 7 and sys.argv[7] == "floor"   # rescale each image by the floor (tried: unstable)
K = 0.42 if FLOOR_SCALE or len(sys.argv) <= 7 else float(sys.argv[7])
out.mkdir(parents=True, exist_ok=True); (out / "frames").mkdir(exist_ok=True)
sys.path.insert(0, src)
from drone360 import collision
cm = json.load(open(cw / "path.json")); mpu = cm["metres_per_unit"]; P = np.array(cm["path"]); UP = np.array(cm["up"]) / np.linalg.norm(cm["up"])
C = cm["collision"]; grid = collision.decode(open(cw / "occ.bin", "rb").read(), C); go = np.array(C["origin"]); gv = C["voxel"]
def solid(p):
    i = np.floor((np.asarray(p) - go) / gv).astype(int)
    return bool(((i >= 0) & (i < grid.shape)).all() and grid[tuple(i)])
def ray(p, d, maxd=20.0):
    s = np.arange(gv / 2, maxd, gv / 3); pts = p[None] + d[None] * s[:, None]
    i = np.floor((pts - go) / gv).astype(int); ok = ((i >= 0) & (i < grid.shape)).all(1)
    h = np.zeros(len(s), bool); h[ok] = grid[tuple(i[ok].T)]
    return float(s[h.argmax()]) if h.any() else maxd

# horizontal frame
a = np.cross(UP, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(UP, a)
def hdir(yaw): return math.cos(yaw) * a + math.sin(yaw) * b
def yaw_of(v): v = v - UP * v.dot(UP); return math.atan2(v.dot(b), v.dot(a))

# route: path points every ~8 m, shifted sideways alternately
L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
START_L, END_L = 22.0, 100.0                             # the out leg: from the far corner, along the whole aisle
marks = np.arange(START_L + 8.0, END_L, 8.0)
HGT0 = float(np.median(P @ UP))
route = []
for j, m in enumerate(marks):
    i = int(np.searchsorted(L, m)); i = min(i, len(P) - 2)
    t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; r = np.cross(t, UP); r /= np.linalg.norm(r)
    side = 1 if j % 2 == 0 else -1
    base = P[i] - UP * (P[i] @ UP) + UP * HGT0
    free = ray(base, r * side, OFF + 2.0)                 # the waypoint stays 2 m clear of whatever is there
    route.append(base + r * side * max(0.0, min(OFF, free - 2.0)))
route.append(P[int(np.searchsorted(L, END_L))])
route = np.array(route)
# level flight at the path's median height (the take-off and landing are close to the ground)
HGT = float(np.median(P @ UP))
level = lambda x: x - UP * (x @ UP) + UP * HGT
route = np.array([level(q) for q in route])

SCALES = []
STAB, STAB_A = {"ema": None}, 0.3
STABILISE = os.environ.get("SIM_STABILISE", "1") == "1"

# renderer and depth network
os.chdir(rd)
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup
cfg = sorted(rd.glob("outputs/*/splatfacto/*/config.yml"))[-1]
_, pipeline, _, _ = eval_setup(cfg, test_mode="inference"); model = pipeline.model
W, H, FOV = 256, 192, 90.0; FX = (W / 2) / math.tan(math.radians(FOV) / 2)
if mode == "da":
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    proc = AutoImageProcessor.from_pretrained(name); net = AutoModelForDepthEstimation.from_pretrained(name).to(model.device).eval()
def render(p, yaw):
    f = hdir(yaw); r = np.cross(f, UP); r /= np.linalg.norm(r); u = np.cross(r, f)
    pose = torch.tensor(np.stack([r, u, -f, p / mpu], 1)[None], dtype=torch.float32)
    cam = Cameras(fx=FX, fy=FX, cx=W / 2, cy=H / 2, width=W, height=H, camera_type=CameraType.PERSPECTIVE, camera_to_worlds=pose).to(model.device)
    with torch.no_grad():
        o = model.get_outputs_for_camera(cam)
    return (o["rgb"].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
rows_off = (H / 2 - (np.arange(H) + 0.5)) / FX           # tan of each image row's angle above the horizon
FLOOR_ROWS, FLOOR_COLS = slice(int(H * 0.85), H), slice(int(W * 0.3), int(W * 0.7))
def depth_da(rgb, p):
    """Depth Anything's metric output, rescaled on every image with the height above the floor (which a drone
    measures with its downward sensor): the floor just below the image centre must lie at height / tan(angle).
    Its own metric scale changes from view to view (0.4-1.2 x on these renders), the floor does not lie."""
    x = proc(images=Image.fromarray(rgb), return_tensors="pt").to(model.device)
    with torch.no_grad():
        d = net(**x).predicted_depth
    d = torch.nn.functional.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    hgt = ray(p, -UP, 5.0)
    expect = hgt / -rows_off[FLOOR_ROWS, None]
    s = float(np.median(expect / np.maximum(d[FLOOR_ROWS, FLOOR_COLS], 1e-3)))
    s = K if not FLOOR_SCALE or not np.isfinite(s) or hgt >= 5.0 else min(max(s, 0.1), 5.0)
    SCALES.append(s)
    d = d * s
    # The network's overall scale jumps from one frame to the next (turning 25 deg can move every distance from
    # 0.8 m to 4.5 m at once). Keep the per-frame median consistent over time (exponential average), so only the
    # structure inside the image and slow changes pass through.
    m = float(np.median(d))
    STAB["ema"] = m if STAB["ema"] is None else (1 - STAB_A) * STAB["ema"] + STAB_A * m
    return d * (STAB["ema"] / max(m, 1e-3)) if STABILISE else d

def depth_oracle(p, yaw):
    f = hdir(yaw); r = np.cross(f, UP); r /= np.linalg.norm(r); u = np.cross(r, f)
    dd = np.full((H, W), 20.0)
    for col in range(4, W, 8):
        for row in range(int(H * 0.35), int(H * 0.75), 8):
            d = f + (col - W / 2) / FX * r - (row - H / 2) / FX * u; n = np.linalg.norm(d)
            dd[row:row + 8, col - 4:col + 4] = ray(p, d / n) / n
    return dd

SECTORS = 9; HALF = math.radians(FOV / 2)
sec_ang = [math.atan(((k + 0.5) / SECTORS * W - W / 2) / FX) for k in range(SECTORS)]
ROWS = slice(int(H * 0.40), int(H * 0.60))                # the horizon band: what is ahead at flight height (+-10 deg)
def clearances(depth):
    """Nearest obstacle per image sector, from the horizon band only: the floor and ceiling enter this band only
    several metres away, so whatever is close in it is at the drone's own height (a car, a pillar, a wall)."""
    band = depth[ROWS]
    return [float(np.percentile(band[:, int(k * W / SECTORS):int((k + 1) * W / SECTORS)], 5)) for k in range(SECTORS)]

STEP, SAFE, STOP, MAXTURN = 0.25, 1.5, 0.6, math.radians(25)
REACH = 2.0                                               # a waypoint counts as reached within 2 m (GPS-like)

LAST = {"turn": 0.0, "fwd": True}

def fly(p, yaw, route, max_steps, frames_dir=None):
    """Fly from p toward the route's waypoints. Returns the trajectory, the log, and the counts."""
    wp, steps, collisions, inside_m, near_misses, traj, log = 0, 0, 0, 0.0, 0, [p.tolist()], []
    in_collision, prev_pick, commit, stall = False, yaw, 0, 0
    LAST["turn"], LAST["fwd"] = 0.0, True; STAB["ema"] = None
    while wp < len(route) and steps < max_steps:
        steps += 1
        h = route[wp] - p; h_flat = h - UP * h.dot(UP)
        if np.linalg.norm(h_flat) < REACH or (wp + 1 < len(route) and np.linalg.norm(route[wp + 1] - p) < np.linalg.norm(route[wp + 1] - route[wp])):
            wp += 1; continue
        goal = (yaw_of(h_flat) - yaw + math.pi) % (2 * math.pi) - math.pi
        rgb = render(p, yaw) if (mode != "oracle" or frames_dir is not None) else None
        clr = None
        if mode == "blind":
            turn, go_fwd = max(-MAXTURN, min(MAXTURN, goal)), True
        else:
            depth = depth_da(rgb, p) if mode == "da" else depth_oracle(p, yaw)
            clr = clearances(depth)
            if commit > 0:                                # escaping: keep the chosen heading for a few steps
                commit -= 1; target = prev_pick - yaw
            elif abs(goal) > HALF and min(clr) >= SAFE:
                target = goal                             # goal outside the view and nothing near: turn to it
            else:
                g = max(-HALF, min(HALF, goal))
                cost = [abs(sa - g) + 0.3 * abs(sa - (prev_pick - yaw)) + (0 if c >= SAFE else 5.0 + (SAFE - c)) for sa, c in zip(sec_ang, clr)]
                k = int(np.argmin(cost)); target = sec_ang[k]
                if clr[k] < SAFE:                         # nothing clear in view: turn toward the clearest side
                    target = MAXTURN * (1 if np.argmax(clr) >= SECTORS // 2 else -1) * 2
            target = (target + math.pi) % (2 * math.pi) - math.pi
            turn = max(-MAXTURN, min(MAXTURN, target))
            prev_pick = yaw + target
            mid = SECTORS // 2
            go_fwd = abs(target) < math.radians(35) and min(clr[mid - 1:mid + 2]) >= STOP
            stall = 0 if go_fwd else stall + 1
            if stall > 12:                                # stuck: the way in front is closed, turn around and go back a little
                prev_pick = yaw + math.pi; commit = 12; stall = 0
        if mode != "blind":
            # two opposite turns in a row without moving = dithering: keep turning the same way for a few steps
            if not go_fwd and LAST["turn"] * turn < 0 and not LAST["fwd"] and commit == 0:
                prev_pick = yaw + math.copysign(math.pi / 2, LAST["turn"]); commit = 6
                turn = math.copysign(MAXTURN, LAST["turn"])
            LAST["turn"], LAST["fwd"] = turn, go_fwd
        yaw += turn
        if go_fwd:
            q = p + hdir(yaw) * STEP
            hit = solid(q)
            if hit and not in_collision:
                collisions += 1
            if hit:
                inside_m += STEP
            in_collision = hit
            if not hit or mode == "blind":                # the blind drone flies on through, to count every crash
                p = q
        real_ahead = ray(p, hdir(yaw))
        near_misses += real_ahead < 0.4
        traj.append(p.tolist())
        log.append({"step": steps, "wp": wp, "pos": p.round(3).tolist(), "yaw": round(yaw, 3), "fwd": bool(go_fwd),
                    "clear": None if clr is None else [round(c, 2) for c in clr], "real_ahead": round(real_ahead, 2)})
        if frames_dir is not None and rgb is not None and steps % 2 == 0:
            Image.fromarray(rgb).save(frames_dir / f"{steps:05d}.jpg", quality=85)
    return dict(wp=wp, steps=steps, collisions=collisions, inside_m=inside_m, near_misses=near_misses, traj=traj, log=log)

# Test A: the route along the aisle
p = level(P[int(np.searchsorted(L, START_L))]); yaw = yaw_of(route[0] - p)
A = fly(p, yaw, route, 1600, out / "frames")
wp, steps, collisions, near_misses, traj, log = A["wp"], A["steps"], A["collisions"], A["near_misses"], A["traj"], A["log"]

# Test B: 40 short flights from random points of the path in random directions, 15 m straight ahead as the goal
rng = np.random.default_rng(7)
B = []
for t in range(40):
    i = int(rng.integers(5, len(P) - 5)); p0 = level(P[i]); y0 = float(rng.uniform(-math.pi, math.pi))
    if solid(p0):
        continue
    r = fly(p0, y0, [p0 + hdir(y0) * 15.0], 80)
    B.append({"start": p0.round(3).tolist(), "yaw": round(y0, 3), "collisions": r["collisions"], "inside_m": r["inside_m"],
              "moved_m": float(np.linalg.norm(np.array(r["traj"][-1]) - p0)), "traj": r["traj"]})
print(f"test B: {len(B)} flights, with a collision {sum(b['collisions'] > 0 for b in B)}, collisions {sum(b['collisions'] for b in B)}", flush=True)
reached = wp >= len(route)
res = {"mode": mode, "offset_m": OFF, "scale": K, "steps": steps, "waypoints": len(route), "reached_waypoints": int(min(wp, len(route))),
       "finished": bool(reached), "collisions": collisions, "near_misses_steps": int(near_misses),
       "distance_m": float(np.sum(np.linalg.norm(np.diff(np.array(traj), axis=0), axis=1))), "inside_solid_m": A["inside_m"],
       "B_flights": len(B), "B_with_collision": int(sum(b["collisions"] > 0 for b in B)), "B_collisions": int(sum(b["collisions"] for b in B)),
       "B_inside_solid_m": float(sum(b["inside_m"] for b in B)), "B_median_moved_m": float(np.median([b["moved_m"] for b in B])) if B else 0.0,
       "scale_median": float(np.median(SCALES)) if SCALES else None, "scale_p10_p90": [float(np.percentile(SCALES, 10)), float(np.percentile(SCALES, 90))] if SCALES else None}
json.dump({"result": res, "route": route.tolist(), "trajectory": traj, "log": log, "B": B}, open(out / "sim.json", "w"))
print(json.dumps(res))
