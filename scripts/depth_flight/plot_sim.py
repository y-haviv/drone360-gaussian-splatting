import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[1]); from drone360 import collision
cw = sys.argv[2]; outpng = sys.argv[3]; runs = sys.argv[4:]
m = json.load(open(cw + "/path.json")); c = m["collision"]; g = collision.decode(open(cw + "/occ.bin", "rb").read(), c); o = np.array(c["origin"]); v = c["voxel"]
P = np.array(m["path"]); h = int(np.floor((np.median(P[:, 2]) - o[2]) / v)); band = g[:, :, h - 1:h + 2].any(2)
fig, ax = plt.subplots(figsize=(10, 10)); ax.imshow(band.T, origin="lower", extent=[o[0], o[0] + g.shape[0] * v, o[1], o[1] + g.shape[1] * v], cmap="Greys", alpha=0.7)
cols = {"blind": "#d62728", "oracle": "#2ca02c", "da": "#1f77b4"}
for r in runs:
    d = json.load(open(r + "/sim.json")); T = np.array(d["trajectory"]); R = np.array(d["route"]); res = d["result"]
    ax.plot(T[:, 0], T[:, 1], "-", color=cols.get(res["mode"], "k"), lw=1.6, label=f"{res['mode']}: {res['reached_waypoints']}/{res['waypoints']} waypoints, {res['collisions']} collisions")
ax.plot(R[:, 0], R[:, 1], "o", color="#e8a400", ms=6, label="route waypoints"); ax.plot(P[:, 0], P[:, 1], ":", color="#e8a400", lw=1)
ax.legend(loc="lower right"); ax.set_title("Simulated flights inside the car park model (black = solid at flight height)")
fig.savefig(outpng, dpi=90, bbox_inches="tight")
