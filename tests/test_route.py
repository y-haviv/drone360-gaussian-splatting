import json
import zlib

import numpy as np

from drone360 import route


def corridor_map(voxel=0.2):
    """An L-shaped corridor 2 m wide and 2.6 m high (a 25 m leg, then a 25 m leg at a right angle), and a path
    that flies out to the end of both legs and back."""
    origin = np.array([-2.0, -1.0, -2.0])
    solid = np.ones((150, 25, 150), bool)
    def carve(x0, x1, z0, z1):
        i = lambda v, o: int(round((v - o) / voxel))
        solid[i(x0, origin[0]):i(x1, origin[0]), i(0.0, origin[1]):i(2.6, origin[1]), i(z0, origin[2]):i(z1, origin[2])] = False
    carve(0, 25, 0, 2)
    carve(23, 25, 0, 25)
    out = [[x, 1.2, 1.0] for x in np.arange(0.5, 24.0, 1.0)] + [[24.0, 1.2, z] for z in np.arange(1.0, 24.0, 1.0)]
    path = np.array(out + out[::-1], float)
    return solid, origin, voxel, path, np.array([0.0, 1.0, 0.0])


def test_distance_field():
    solid = np.zeros((7, 7, 7), bool)
    solid[3, 3, 3] = True
    d = route.distance_field(solid, 0.2, dmax=1.0)
    assert d[3, 3, 3] == 0 and abs(d[4, 3, 3] - 0.2) < 1e-6 and abs(d[3, 5, 3] - 0.4) < 1e-6
    assert abs(d[0, 0, 0] - 1.0) < 1e-6          # capped (9 steps away)
    assert abs(d[3, 3, 0] - 0.6) < 1e-6          # no wrap-around from the far edge


def test_route_visits_the_ends_and_keeps_off_the_walls():
    solid, origin, voxel, path, up = corridor_map()
    res = route.plan(solid, origin, voxel, path, up, goals=2)
    goals = np.array(res["goals"])
    # the two farthest places of the flight: the ends of the two legs
    assert np.linalg.norm(goals[0] - [23.5, 1.2, 1.0]) < 1.5 and np.linalg.norm(goals[1] - [24.0, 1.2, 23.0]) < 1.5
    assert len(res["legs"]) == 3
    assert np.allclose(res["route"][0], path[0]) and np.allclose(res["route"][-1], path[0])
    # never inside a wall, and not longer than the flight
    for p in route.dense(np.array(res["route"]), 0.05):
        c = tuple(np.floor((p - origin) / voxel).astype(int))
        assert not solid[c]
    assert res["route_length_m"] <= res["flown_length_m"] + 1e-6
    assert res["route_wall_distance"]["below_0.2m_pct"] == 0.0


def test_route_is_added_to_the_web_export(tmp_path):
    solid, origin, voxel, path, up = corridor_map()
    meta = {"up": up.tolist(), "path": path.tolist(),
            "collision": {"origin": origin.tolist(), "voxel": voxel, "dims": list(solid.shape)}}
    (tmp_path / "path.json").write_text(json.dumps(meta))
    (tmp_path / "occ.bin").write_bytes(zlib.compress(np.packbits(solid.ravel()).tobytes()))
    (tmp_path / "viewer_standalone.html").write_text(
        '<script type="application/json" id="meta">' + json.dumps(meta) + '</script>\n<script type="module">x</script>')
    s, o, v, p, u = route.load_map(tmp_path)
    assert (s == solid).all() and np.allclose(o, origin)
    res = route.plan(s, o, v, p, u, goals=1)
    assert route.add_to_web(tmp_path, res["route"]) == ["path.json", "viewer_standalone.html"]
    assert json.loads((tmp_path / "path.json").read_text())["route"] == res["route"]
    page = (tmp_path / "viewer_standalone.html").read_text()
    emb = json.loads(page.split('id="meta">')[1].split("</script>")[0])
    assert emb["route"] == res["route"] and '<script type="module">x</script>' in page
    im = route.figure(s, o, v, p, u, res)
    assert im.size[0] > 100 and im.size[1] > 100
