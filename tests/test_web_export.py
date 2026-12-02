"""Browser export: PLY reading, the compact format, quantisation and the overview model."""
import struct
import zlib

import numpy as np
import pytest

from drone360 import web_export as W

N_REST = 45  # splatfacto exports SH degree 3: 15 coefficients per colour channel


def write_ply(path, n, rng):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(N_REST)] + \
            ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = rng.normal(size=(n, len(names))).astype(np.float32)
    v = {k: data[:, i] for i, k in enumerate(names)}
    v["opacity"][:] = 3.0                                   # opaque (sigmoid ~ 0.95)
    for k in ("scale_0", "scale_1", "scale_2"):
        v[k][:] = np.log(0.01)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + \
             "".join(f"property float {k}\n" for k in names) + "end_header\n"
    path.write_bytes(header.encode() + data.tobytes())
    return v


def test_read_ply_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    v = write_ply(tmp_path / "m.ply", 100, rng)
    r = W.read_ply(tmp_path / "m.ply")
    assert set(r) == set(v)
    for k in v:
        np.testing.assert_array_equal(r[k], v[k])


def test_quantize_roundtrip_error_is_small():
    rng = np.random.default_rng(1)
    n = 5000
    xyz = rng.uniform(-50, 50, (n, 3))
    log_scale = rng.uniform(-6, 0, (n, 3))
    rot = rng.normal(size=(n, 4))
    f_dc = rng.normal(size=(n, 3))
    opacity = rng.uniform(0.01, 0.99, n)
    sh = rng.normal(scale=0.05, size=(n, 3, 8))
    xyz2, ls2, rot2, dc2, op2, sh2 = W.dequantize(W.quantize(xyz, log_scale, rot, f_dc, opacity, sh))
    assert np.abs(xyz2 - xyz).max() < 1e-4                       # float32 positions
    assert np.abs(ls2 - log_scale).max() < 5e-3                   # float16
    rot_n = rot / np.linalg.norm(rot, axis=1, keepdims=True)
    assert np.abs(np.abs((rot2 * rot_n).sum(1)) - 1).max() < 1e-3  # same rotation (int8 per component)
    assert np.abs(dc2 - f_dc).max() < 5e-3
    assert np.abs(op2 - opacity).max() <= 0.5 / 255 + 1e-6 or np.abs(op2 - np.clip(opacity, 1 / 255, 254 / 255)).max() <= 0.5 / 255 + 1e-6
    inside = np.abs(sh) <= np.percentile(np.abs(sh), 99.9)
    assert np.abs(sh2 - sh)[inside].max() < 0.5 / 127 * np.percentile(np.abs(sh), 99.9) + 1e-6


def test_compact_header_and_size(tmp_path):
    rng = np.random.default_rng(2)
    v = write_ply(tmp_path / "m.ply", 1000, rng)
    data, stats = W.to_compact(v, metres_per_unit=2.0, sh_degree=2)
    magic, version, n, k = data[:4], *struct.unpack("<III", data[4:16])
    assert magic == W.COMPACT_MAGIC and version == 2 and k == 8
    assert n == stats["gaussians_out"] == 1000               # nothing faint or huge in this model
    # header (44 bytes) + float32 position, float16 scale, int8 rotation, float16 colour, uint8 opacity, int8 SH
    assert len(data) == 44 + n * (12 + 6 + 4 + 6 + 1 + 3 * k)
    lo = struct.unpack("<3f", data[16:28])
    assert np.allclose(lo, np.stack([v["x"], v["y"], v["z"]], 1).min(0) * 2.0, atol=1e-4)
    assert len(zlib.compress(data)) < len(data)


def test_compact_removes_faint_gaussians(tmp_path):
    rng = np.random.default_rng(3)
    v = write_ply(tmp_path / "m.ply", 500, rng)
    v["opacity"][:50] = -6.0                                  # sigmoid ~ 0.0025: almost transparent
    _, stats = W.to_compact(v, 1.0, 2)
    assert stats["floaters_removed"] == 50 and stats["gaussians_out"] == 450


def test_sh_degree_selects_coefficients(tmp_path):
    rng = np.random.default_rng(4)
    v = write_ply(tmp_path / "m.ply", 10, rng)
    for deg, k in ((0, 0), (1, 3), (2, 8)):
        data, stats = W.to_compact(v, 1.0, deg)
        assert struct.unpack("<I", data[12:16])[0] == k == stats["sh_coeffs_per_channel"]


def test_overview_mask_cuts_the_ceiling():
    rng = np.random.default_rng(5)
    path = [[x, 0.0, 1.0] for x in np.linspace(0, 20, 40)]   # flight at 1 m height along x
    floor = np.c_[rng.uniform(0, 20, 3000), rng.uniform(-3, 3, 3000), np.zeros(3000)]
    ceiling = np.c_[rng.uniform(0, 20, 3000), rng.uniform(-3, 3, 3000), np.full(3000, 2.5)]
    xyz = np.vstack([floor, ceiling])
    opacity = np.full(len(xyz), 0.9)
    mask, cut = W.overview_mask(xyz, opacity, path, [0, 0, 1], keep=1.0)
    assert 2.0 < cut < 2.5                                    # 0.25 m below the densest layer above the path
    assert mask[:3000].all() and not mask[3000:].any()        # floor kept, ceiling removed


def test_overview_mask_without_ceiling_keeps_a_margin():
    path = [[x, 0.0, 1.0] for x in np.linspace(0, 20, 40)]
    xyz = np.c_[np.linspace(0, 20, 500), np.zeros(500), np.zeros(500)]
    mask, cut = W.overview_mask(xyz, np.full(500, 0.9), path, [0, 0, 1], keep=1.0)
    assert cut == pytest.approx(2.0)                          # path max + 1 m when there is no ceiling
    assert mask.all()


def test_overview_mask_outdoors_keeps_the_ground_far_below():
    # a flight 60 m above the ground, which is seen far to the side: the indoor limits (3 m below the
    # path, 8 m around it) would remove everything
    rng = np.random.default_rng(6)
    path = [[x, 0.0, 60.0] for x in np.linspace(0, 150, 40)]
    ground = np.c_[rng.uniform(-50, 200, 20000), rng.uniform(-80, 80, 20000), rng.normal(0, 0.3, 20000)]
    mask, cut = W.overview_mask(ground, np.full(len(ground), 0.9), path, [0, 0, 1], keep=1.0)
    assert cut == pytest.approx(61.0)                         # no ceiling outdoors
    assert mask.mean() > 0.95                                 # the ground stays in the overview


def test_overview_mask_outdoors_keeps_uneven_ground():
    # outdoor ground is not flat: 60 m below the path on average, sloping by +-10 m
    rng = np.random.default_rng(7)
    path = [[x, 0.0, 60.0] for x in np.linspace(0, 150, 40)]
    xy = np.c_[rng.uniform(-50, 200, 20000), rng.uniform(-80, 80, 20000)]
    z = 10.0 * np.sin(xy[:, 0] / 40.0) + rng.normal(0, 0.3, 20000)
    mask, _ = W.overview_mask(np.c_[xy, z], np.full(len(z), 0.9), path, [0, 0, 1], keep=1.0)
    assert mask.mean() > 0.95


def test_overview_mask_vertical_climb_sees_far():
    # a climb from 8 m to 120 m: from the top the ground is seen far to the side, so the radius must follow
    # the highest point of the path, not the lowest
    rng = np.random.default_rng(8)
    path = [[0.0, 0.0, z] for z in np.linspace(8, 120, 40)]
    ground = np.c_[rng.uniform(-150, 150, 20000), rng.uniform(-150, 150, 20000), rng.normal(0, 0.3, 20000)]
    below = np.c_[rng.uniform(-4, 4, (2000, 2)), rng.normal(0, 0.3, 2000)]   # the ground right under the drone
    xyz = np.vstack([ground, below])
    mask, _ = W.overview_mask(xyz, np.full(len(xyz), 0.9), path, [0, 0, 1], keep=1.0)
    assert mask.mean() > 0.95


def test_estimated_scale_without_telemetry():
    # 3 points 0.5 units apart in total 1 unit; 10 s of flight at 3 m/s = 30 m -> 30 m per unit
    path = [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]]
    assert abs(W.estimated_metres_per_unit(path, 10.0, 3.0) - 30.0) < 1e-9
    assert W.estimated_metres_per_unit([[0, 0, 0]], 10.0) is None
    assert W.estimated_metres_per_unit(path, 0.0) is None
