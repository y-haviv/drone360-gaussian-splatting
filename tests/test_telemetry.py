"""Telemetry helpers: protobuf decoding of the OSV metadata and the COLMAP-telemetry alignment."""
import struct

import numpy as np

from drone360 import telemetry as T


def varint(n):
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def test_varint():
    for n in (0, 1, 127, 128, 300, 2 ** 35 + 7):
        assert T._varint(varint(n), 0) == (n, len(varint(n)))


def test_walk_nested_message():
    inner = varint((1 << 3) | 0) + varint(42) + varint((2 << 3) | 5) + struct.pack("<f", 1.5)
    msg = varint((3 << 3) | 2) + varint(len(inner)) + inner + varint((4 << 3) | 1) + struct.pack("<d", -2.25)
    out = []
    assert T._walk(msg, 0, "", out)
    assert out == [(".3.1", 42), (".3.2", 1.5), (".4", -2.25)]


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    B = 7.27 * (R @ A.T).T + np.array([1.0, -2.0, 3.0])
    s, R2, t, res = T._umeyama(A, B)
    assert abs(s - 7.27) < 1e-9 and np.allclose(R2, R) and np.allclose(t, [1, -2, 3]) and res.max() < 1e-9


def test_compare_keeps_height_on_a_level_flight(tmp_path):
    """A nearly level indoor flight with one 2 m drop (a floor down a staircase). The telemetry is north-east-down;
    the COLMAP frame is a rotated, scaled copy of east-north-up. The fit must not mirror the height."""
    import json
    n = 200
    s = np.linspace(0, 1, n)
    east, north = 30 * s, 8 * np.sin(6 * s)                    # a winding corridor, 30 m long
    up = np.where((s > 0.5) & (s < 0.8), -2.0, 0.0)              # 2 m lower for a while
    enu = np.stack([east, north, up], 1)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) @ R        # COLMAP: up is -y, yawed by 0.7 rad
    colmap = 0.25 * (R @ enu.T).T + [3.0, 1.0, -2.0]
    frames = [{"file_path": f"images/frame_{k + 1:05d}.png", "transform_matrix": [[1, 0, 0, p[0]], [0, 1, 0, p[1]],
               [0, 0, 1, p[2]], [0, 0, 0, 1]]} for k, p in enumerate(colmap)]
    (tmp_path / "transforms.json").write_text(json.dumps({"frames": frames}))
    rows = ["frame,t_us,pos_x,pos_y,pos_z,vel_x,vel_y"]
    for k, p in enumerate(enu):                                   # one telemetry record per frame, 1 s apart
        rows.append(f"{k + 1},{k * 1_000_000},{p[1]},{p[0]},{-p[2]},0,0")
    (tmp_path / "tel.csv").write_text("\n".join(rows))
    r = T.compare(tmp_path / "transforms.json", tmp_path / "tel.csv", 1.0, 1)
    assert r["rms_m"] < 1e-6 and r["rms_vertical_m"] < 1e-6
    assert abs(r["scale_m_per_colmap_unit"] - 4.0) < 1e-6
