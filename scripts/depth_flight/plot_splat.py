"""Top view of a sim_splat.py experiment: the 40 short flights (test B) and the routes (test A) for several modes.
usage: python plot_splat.py <scene dir> <dir with one <prefix><mode> output per mode> <out.png> <mode,mode,...> [prefix=rr_]"""
import json, sys, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
scene, simdir, outpng = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
modes = sys.argv[4].split(",")
prefix = sys.argv[5] if len(sys.argv) > 5 else "rr_"
titles = dict(blind="Blind", oracle="True depth", da="Depth Anything, fixed scale", da_vio="+ scale from sparse points",
              da_map="+ obstacle memory", da_vio_map="+ scale and memory")
z = np.load(scene / "grid.npz"); sh = tuple(z["shape"]); g = np.unpackbits(z["occ"])[:np.prod(sh)].reshape(sh).astype(bool)
o, c = z["origin"], float(z["cell"]); sc = json.load(open(scene / "scenario.json"))
j = int((sc["y_fly"] - o[1]) / c); sl = g[:, j - 5:j + 6, :].any(1)
ext = [o[0], o[0] + sh[0] * c, o[2], o[2] + sh[2] * c]
fr = np.argwhere(~sl); lo_, hi_ = fr.min(0) * c - 1.0, (fr.max(0) + 1) * c + 1.0       # view: the free space + 1 m
view = (o[0] + lo_[0], o[0] + hi_[0], o[2] + lo_[1], o[2] + hi_[1])
fig, axs = plt.subplots(2, len(modes), figsize=(4.2 * len(modes), 7.6))
for k, m in enumerate(modes):
    d = json.load(open(simdir / f"{prefix}{m}" / "sim.json")); r = d["result"]
    for row, key in ((0, "B"), (1, "A")):
        ax = axs[row, k]; ax.imshow(sl.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.6, aspect="equal")
        for f in d[key]:
            t = np.array(f["traj"]); bad = f["collisions"] > 0 if key == "B" else f["reached"] < f["of"]
            ax.plot(t[:, 0], t[:, 2], "-", lw=1.1, color="#d62728" if bad else "#1f77b4", alpha=.85)
            ax.plot(t[0, 0], t[0, 2], "o", ms=2.5, color="k")
        if key == "A":
            for rt in sc["routes"]:
                w = np.array(rt["waypoints"]); ax.plot(w[:, 0], w[:, 2], "x", ms=4, color="#2ca02c")
        ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if key == "B": ax.set_title(f"{titles[m]}\n40 short flights: {r['B_with_collision']} hit something", fontsize=9)
        else: ax.set_title(f"{len(sc['routes'])} routes: {r['A_reached']} of {r['A_waypoints']} waypoints", fontsize=9)
plt.tight_layout(); plt.savefig(outpng, dpi=130)
