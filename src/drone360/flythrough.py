"""Render a smooth fly-through video of a trained run along the drone's own flight path.

    scripts\\windows\\flythrough.bat <run_name> [--seconds 25] [--res 1280x720] [--fov 90] [--pitch 0]

Output: runs/<run_name>/flythrough.mp4
The camera follows the (smoothed) positions where the 360 camera actually was, and looks
in the direction of travel with a level horizon (or tilted down by --pitch degrees, for flights high
above the ground). Every view direction from those positions
was seen by the 360 camera, so the video stays sharp (unlike free navigation far off the path).
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

from drone360.common import KIT, kit_env


def outer():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--fov", type=float, default=90.0, help="horizontal field of view, degrees")
    ap.add_argument("--pitch", type=float, default=0.0,
                    help="tilt the view down by this many degrees (e.g. 30 for a flight high above the ground)")
    a = ap.parse_args()
    rd = KIT / "runs" / a.run
    cfgs = sorted((rd / "outputs").glob("*/splatfacto/*/config.yml"))
    if not cfgs:
        print(f"no trained model in {rd}")
        sys.exit(1)
    cmd = [sys.executable, "-m", "drone360.flythrough", "--inner", str(cfgs[-1].relative_to(rd)),
           str(a.seconds), a.res, str(a.fov), str(a.pitch)]
    sys.exit(subprocess.call(cmd, cwd=rd, env=kit_env()))


def inner(cfg, seconds, res, fov, pitch=0.0):
    import numpy as np
    import torch
    from nerfstudio.cameras.camera_paths import get_interpolated_camera_path
    from nerfstudio.cameras.cameras import Cameras, CameraType
    from nerfstudio.scripts.render import _render_trajectory_video
    from nerfstudio.utils.eval_utils import eval_setup

    _, pipeline, _, _ = eval_setup(Path(cfg), test_mode="inference")
    dp = pipeline.datamanager.dataparser
    names, c2ws = [], []
    for split in ("train", "test"):
        o = dp.get_dataparser_outputs(split=split)
        names += [Path(f).stem for f in o.image_filenames]
        c2ws.append(o.cameras.camera_to_worlds)
    c2w = torch.cat(c2ws).numpy()                      # (N,3,4), model space
    idx = np.array([int(n.split("_")[-1]) - 1 for n in names])
    groups = {}
    for i, k in enumerate(idx):
        groups.setdefault(k // 8, []).append(i)        # 8 crops of one 360 frame share one centre
    order = sorted(groups)
    pos = np.array([c2w[groups[g], :, 3].mean(0) for g in order])
    spread = max(np.ptp(c2w[groups[g], :, 3], axis=0).max() for g in order)
    print(f"{len(order)} positions on the flight path (crop-centre spread {spread:.4f})")

    up = c2w[:, :, 1].mean(0)
    up /= np.linalg.norm(up)

    def smooth(x, w):
        out = np.empty_like(x)
        for i in range(len(x)):
            out[i] = x[max(0, i - w):i + w + 1].mean(0)
        return out

    p = smooth(pos, 2)
    fwd, last = [], None
    for i in range(len(p)):
        d = p[min(len(p) - 1, i + 3)] - p[max(0, i - 3)]
        d = d - up * d.dot(up)                         # keep the horizon level
        n = np.linalg.norm(d)
        f = d / n if n > 1e-6 else last
        if f is None:
            f = np.cross(up, [1.0, 0.0, 0.0])
            f /= np.linalg.norm(f)
        fwd.append(f)
        last = f
    fwd = smooth(np.array(fwd), 3)
    poses = []
    tilt = math.radians(pitch)
    for pi, f in zip(p, fwd):
        f = f / np.linalg.norm(f)
        f = math.cos(tilt) * f - math.sin(tilt) * up   # look down by `pitch` degrees
        r = np.cross(f, up); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        poses.append(np.stack([r, u, -f, pi], axis=1))   # OpenGL camera: looks along -z
    poses = torch.tensor(np.array(poses), dtype=torch.float32)

    w, h = (int(v) for v in res.lower().split("x"))
    fx = (w / 2) / math.tan(math.radians(fov) / 2)
    keys = Cameras(fx=fx, fy=fx, cx=w / 2, cy=h / 2, camera_type=CameraType.PERSPECTIVE,
                   camera_to_worlds=poses)
    total = int(seconds * 30)
    steps = max(1, round(total / max(1, len(poses) - 1)))
    path = get_interpolated_camera_path(keys, steps=steps, order_poses=False)
    out = Path("flythrough.mp4").resolve()
    print(f"rendering {path.size} frames at {w}x{h} -> {out}")
    _render_trajectory_video(pipeline, path, out, ["rgb"], seconds=path.size / 30.0, output_format="video")
    print(f"done: {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--inner":
        inner(sys.argv[2], float(sys.argv[3]), sys.argv[4], float(sys.argv[5]),
              float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
    else:
        outer()
