import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[1]); from drone360 import collision
cw = sys.argv[2]; out = sys.argv[3]; runs = sys.argv[4:]
m = json.load(open(cw + "/path.json")); c = m["collision"]; g = collision.decode(open(cw + "/occ.bin", "rb").read(), c); o = np.array(c["origin"]); v = c["voxel"]
P = np.array(m["path"]); h = int(np.floor((np.median(P[:, 2]) - o[2]) / v)); band = g[:, :, h - 1:h + 2].any(2)
names = {"blind": "Blind (no depth)", "oracle": "True depth (upper bound)", "da": "Depth Anything V2 only"}
fig, axs = plt.subplots(1, len(runs), figsize=(6.2 * len(runs), 6.6))
for ax, r in zip(axs, runs):
    d = json.load(open(r + "/sim.json")); res = d["result"]
    ax.imshow(band.T, origin="lower", extent=[o[0], o[0] + g.shape[0] * v, o[1], o[1] + g.shape[1] * v], cmap="Greys", alpha=0.55)
    for b in d["B"]:
        T = np.array(b["traj"]); bad = b["collisions"] > 0
        ax.plot(T[:, 0], T[:, 1], "-", color="#d62728" if bad else "#1f77b4", lw=1.4, alpha=0.9)
        ax.plot(T[0, 0], T[0, 1], "o", color="k", ms=2.5)
        if bad: ax.plot(T[-1, 0], T[-1, 1], "x", color="#d62728", ms=7, mew=2)
    ax.set_title(f"{names[res['mode']]}\n{res['B_with_collision']} of {res['B_flights']} flights hit something", fontsize=12)
    ax.set_xlim(-25, 35); ax.set_ylim(-32, 30); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("40 short flights from random points of the car park model, in random directions (red = collision)", fontsize=13)
fig.savefig(out, dpi=95, bbox_inches="tight")
