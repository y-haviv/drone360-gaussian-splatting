import math

import numpy as np

from drone360 import track


def test_heading_from_quaternion():
    a = math.radians(90) / 2                       # yaw 90 deg (east) about the down axis
    ypr = track.yaw_pitch_roll(np.array([[math.cos(a), 0, 0, math.sin(a)]]))
    assert abs(ypr[0, 0] - 90) < 1e-6 and abs(ypr[0, 1]) < 1e-6 and abs(ypr[0, 2]) < 1e-6


def test_local_path_is_east_north_up_from_take_off():
    ned = np.array([[10.0, 20.0, -100.0], [11.0, 20.0, -102.0]])   # north, east, down
    enu = track.local_path(ned)
    assert np.allclose(enu, [[0, 0, 0], [0, 1, 2]])


def test_height_drift_removed_only_on_a_closed_loop():
    t = np.linspace(0, 100, 101)
    enu = np.zeros((101, 3)); enu[:, 0] = 10 * np.sin(t / 100 * 2 * np.pi); enu[:, 2] = -0.014 * t   # drifts 1.4 m
    fixed, info = track.close_height(t, enu)
    assert info["applied"] and abs(fixed[-1, 2] - fixed[0, 2]) < 1e-9 and abs(info["end_minus_start_height_m"] + 1.4) < 1e-9
    enu[:, 0] = t                                   # ends 100 m away: left alone
    same, info = track.close_height(t, enu)
    assert not info["applied"] and np.array_equal(same, enu)


def test_srt_records_are_placed_by_time(tmp_path):
    rec = ("{n}\n00:00:00,000 --> 00:00:00,020\n<font size=\"28\">FrameCnt: {n}, DiffTime: 20ms\n2026-07-22 15:28:54.000\n"
           "[iso: 100] [latitude: 52.{n:06d}] [longitude: -2.000000] [rel_alt: 107.000 abs_alt: 161.500] </font>\n\n")
    f = tmp_path / "a.SRT"
    f.write_text("".join(rec.format(n=n) for n in range(1, 6)), encoding="utf-8")
    out = track.read_srt([f], [10.0])
    assert [round(r[0], 3) for r in out] == [10.0, 10.02, 10.04, 10.06, 10.08]   # 50 Hz, after a 10 s part
    assert out[0][1:] == (52.000001, -2.0, 107.0, 161.5)


def test_alignment_to_gps_recovers_the_rotation():
    lat0, lon0 = 52.47, -2.05
    m = math.radians(1) * 6371000
    samples = []
    for k in range(30):
        e, n = 3.0 * k, 1.0 * k                     # true east/north
        th = math.radians(-16.45)                   # the local frame is turned by -16.45 deg
        le, ln = math.cos(th) * e + math.sin(th) * n, -math.sin(th) * e + math.cos(th) * n
        samples.append({"p": [le, ln, 0.0], "gps": [lat0 + n / m, lon0 + e / (m * math.cos(math.radians(lat0)))]})
    r = track.align_to_gps(samples)
    assert r["aligned"] and abs(r["rotation_deg"] + 16.45) < 0.05 and r["gps_rms_m"] < 0.05


def test_gpx_and_kml_are_written(tmp_path):
    gps = [(0.0, 52.1, -2.1, 100.0, 150.0), (1.0, 52.2, -2.2, 101.0, 151.0)]
    assert track.write_gpx_kml(gps, tmp_path, "t") == ["flight.gpx", "flight.kml"]
    assert '<trkpt lat="52.1000000" lon="-2.1000000">' in (tmp_path / "flight.gpx").read_text()
    assert "-2.2000000,52.2000000,151.00" in (tmp_path / "flight.kml").read_text()
