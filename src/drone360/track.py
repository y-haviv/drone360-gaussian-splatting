"""Fast flight track: the 3D flight path and the 360 view at every point, without building a 3D model.

    python -m drone360.track <flight.OSV> [more parts] [--name NAME] [--fps 1] [--close-height] [--open]

Minutes instead of the hour a 3D model takes. From DJI's own files only:
  * the path: the per-frame telemetry track inside the video (position, height, attitude; see telemetry.py),
    exact for every video frame, so each picture has its own position;
  * the 360 pictures: the low-resolution proxy (.LRF, 1920x960) that the drone records next to every .OSV
    (dual fisheye, stitched here to equirectangular with ffmpeg's v360 filter), or the .OSV itself when there is
    no proxy (slower), or an equirectangular export from DJI Studio (--pano);
  * GPS (outdoors): latitude / longitude from the .SRT file next to the video, written as GPX and KML for
    Google Earth / maps.

The two fisheye lenses of the Avata 360 look up and down; the stitch puts the drone's forward direction at the
centre of every picture (checked on the garage flight: the focus of expansion in straight flight is at the
centre column, and a yaw of -110 deg shifts the picture by +110 deg). The lens field of view used for the stitch is
chosen per flight (the one with the least visible seam at the horizon).

Telemetry height drifts in closed spaces (descents are recorded, climbs partly lost: 1.4 m over 2.5 min in the
garage, see docs/drone360/telemetry.md). --close-height removes that drift linearly in time when the flight ends
where it started (horizontally within 2 m), which is how the drone was flown in the garage.

Output: runs/<name>/track/ with track.json, pano/*.jpg, flight.gpx / flight.kml (GPS only), index.html (viewer
for the folder, served over HTTP) and track_standalone.html (the same viewer with the pictures inside: one file,
opened by double-click, the browser needs internet once for the 3D library). The viewer shows the path in 3D on
one side, the 360 picture of the selected moment on the other, and a timeline with the height profile.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from drone360.common import capture
from drone360.telemetry import extract_telemetry_multi

SEAM_FOVS = range(188, 203, 2)


# ---------------------------------------------------------------- inputs
def companions(video: Path) -> dict:
    """The proxy (.LRF) and subtitle (.SRT) files DJI writes next to a video, matched by name."""
    out = {}
    for ext in (".LRF", ".SRT"):
        for cand in (video.with_suffix(ext), video.with_suffix(ext.lower())):
            if cand.exists() and cand != video:
                out[ext] = cand
                break
    return out


def video_info(video: Path) -> dict:
    r = capture(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                 "stream=index,width,height,r_frame_rate,nb_frames", "-of", "json", video])
    streams = [s for s in json.loads(r.stdout or "{}").get("streams", []) if int(s.get("width", 0)) >= 640]
    if not streams:
        raise RuntimeError(f"no video stream in {video.name}")
    num, den = streams[0]["r_frame_rate"].split("/")
    return {"streams": streams, "fps": float(num) / float(den)}


def frame_count(video: Path) -> int:
    r = capture(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                 "stream=nb_read_packets", "-of", "csv=p=0", video])
    return int(r.stdout.strip().split()[0].rstrip(","))


def picture_filter(kind: str, fov: float, width: int) -> tuple[list, str]:
    """ffmpeg input mapping and filter that turn one video frame into an upright equirectangular picture."""
    h = width // 2
    if kind == "lrf":            # one 2:1 frame, two fisheye circles side by side (up lens, down lens)
        return ["-map", "0:v:0"], f"v360=input=dfisheye:output=equirect:ih_fov={fov}:iv_fov={fov}:pitch=90:w={width}:h={h}"
    if kind == "osv":            # two square fisheye streams
        return [], (f"[0:v:0][0:v:1]hstack=inputs=2,v360=input=dfisheye:output=equirect:ih_fov={fov}:iv_fov={fov}"
                    f":pitch=90:w={width}:h={h}")
    return ["-map", "0:v:0"], f"scale={width}:{h}"     # already equirectangular


def seam_error(video: Path, kind: str, fov: float, t: float) -> float:
    """How visible the seam between the two lenses is (mean difference across the horizon line)."""
    maps, filt = picture_filter(kind, fov, 1280)
    args = ["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", video] + maps
    if kind == "osv":
        args += ["-filter_complex", filt]
    else:
        args += ["-vf", filt]
    import subprocess                                   # binary output: capture() decodes text
    from drone360.common import _resolve, kit_env
    raw = subprocess.run(_resolve(args + ["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"]),
                         capture_output=True, env=kit_env()).stdout
    if len(raw) != 1280 * 640:
        return float("inf")
    a = np.frombuffer(raw, np.uint8).reshape(640, 1280).astype(float)
    return float(np.abs(a[318] - a[321]).mean() - 0.5 * (np.abs(a[300] - a[303]).mean() + np.abs(a[340] - a[343]).mean()))


def best_fov(video: Path, kind: str, duration: float) -> tuple[float, dict]:
    if kind == "pano":
        return 0.0, {}
    times = [duration * f for f in (0.25, 0.5, 0.75)]
    scores = {fov: float(np.mean([seam_error(video, kind, fov, t) for t in times])) for fov in SEAM_FOVS}
    return float(min(scores, key=scores.get)), {str(k): round(v, 2) for k, v in scores.items()}


def extract_pictures(video: Path, kind: str, fov: float, width: int, every: int, out_dir: Path, first_index: int) -> list:
    """Every `every`-th video frame as a JPEG; returns the (global) video frame numbers written."""
    maps, filt = picture_filter(kind, fov, width)
    sel = f"select='not(mod(n\\,{every}))'"
    tmp = out_dir / "_part"
    tmp.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-v", "error", "-y", "-i", video] + maps
    if kind == "osv":
        args += ["-filter_complex", f"{filt},{sel}"]
    else:
        args += ["-vf", f"{sel},{filt}"]
    r = capture(args + ["-fps_mode", "passthrough", "-q:v", "4", str(tmp / "%06d.jpg")])
    if r.returncode != 0 and "fps_mode" in r.stderr:      # ffmpeg older than 5.1
        r = capture(args + ["-vsync", "0", "-q:v", "4", str(tmp / "%06d.jpg")])
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg could not extract the 360 pictures: {r.stderr[-600:]}")
    written = []
    for k, f in enumerate(sorted(tmp.glob("*.jpg"))):
        n = first_index + k * every
        f.replace(out_dir / f"{n:06d}.jpg")
        written.append(n)
    shutil.rmtree(tmp, ignore_errors=True)
    return written


# ---------------------------------------------------------------- telemetry -> path
def yaw_pitch_roll(q: np.ndarray) -> np.ndarray:
    """Attitude quaternion (w, x, y, z; body to north-east-down) -> yaw (heading, clockwise from north),
    pitch, roll in degrees."""
    w, x, y, z = q.T
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    return np.stack([yaw, pitch, roll], 1)


def load_rows(csv_path: Path) -> dict:
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r["pos_x"]]
    f = lambda k: np.array([float(r[k] or 0) for r in rows])
    t = (f("t_us") - f("t_us")[0]) / 1e6
    ned = np.stack([f("pos_x"), f("pos_y"), f("pos_z")], 1)
    q = np.stack([f("att_w"), f("att_x"), f("att_y"), f("att_z")], 1)
    return {"frame": f("frame").astype(int), "t": t, "ned": ned, "vel": np.stack([f("vel_x"), f("vel_y"), f("vel_z")], 1),
            "q": q}


def local_path(ned: np.ndarray) -> np.ndarray:
    """North-east-down positions -> east, north, up metres from the take-off point."""
    e, n, u = ned[:, 1], ned[:, 0], -ned[:, 2]
    return np.stack([e - e[0], n - n[0], u - u[0]], 1)


def close_height(t: np.ndarray, enu: np.ndarray, max_gap: float = 2.0) -> tuple[np.ndarray, dict]:
    """Remove a height drift that grows linearly in time, when the flight ends where it started."""
    gap = float(np.linalg.norm(enu[-1, :2] - enu[0, :2]))
    drift = float(enu[-1, 2] - enu[0, 2])
    if gap > max_gap:
        return enu, {"applied": False, "reason": f"the flight does not end where it started ({gap:.1f} m apart)"}
    out = enu.copy()
    out[:, 2] -= drift * (t - t[0]) / max(t[-1] - t[0], 1e-9)
    return out, {"applied": True, "end_minus_start_height_m": round(drift, 2), "start_end_horizontal_m": round(gap, 2)}


# ---------------------------------------------------------------- GPS from the subtitle file
SRT_RE = re.compile(r"FrameCnt:\s*(\d+),\s*DiffTime:\s*(\d+)ms.*?latitude:\s*([-\d.]+)\]\s*\[longitude:\s*([-\d.]+)\]"
                    r".*?rel_alt:\s*([-\d.]+)\s+abs_alt:\s*([-\d.]+)", re.S)


def read_srt(paths: list, time_offsets: list) -> list:
    """(time [s], latitude, longitude, height above take-off, absolute altitude) of every subtitle record.
    The subtitle rate can differ from the video's (50 Hz with 25 fps video), so records are placed by time
    (the running sum of DiffTime), not by frame number. Latitude / longitude are 0 without a GPS fix."""
    out = []
    for p, off in zip(paths, time_offsets):
        if p is None:
            continue
        t = 0.0
        for m in SRT_RE.finditer(Path(p).read_text(encoding="utf-8", errors="replace")):
            out.append((off + t, float(m[3]), float(m[4]), float(m[5]), float(m[6])))
            t += int(m[2]) / 1000.0
    return out


def align_to_gps(samples: list, min_span_m: float = 10.0) -> dict:
    """Rotation (about the vertical) that best maps the telemetry's local east/north onto GPS east/north, and
    the remaining difference. Needs at least 10 GPS positions spread over min_span_m."""
    G = np.array([s["gps"] for s in samples if "gps" in s], float)
    P = np.array([s["p"][:2] for s in samples if "gps" in s], float)
    if len(G) < 10:
        return {"aligned": False, "reason": "too few GPS positions"}
    lat0 = math.radians(G[:, 0].mean())
    Q = np.stack([(G[:, 1] - G[0, 1]) * math.radians(1) * 6371000 * math.cos(lat0), (G[:, 0] - G[0, 0]) * math.radians(1) * 6371000], 1)
    if np.ptp(Q, axis=0).max() < min_span_m:
        return {"aligned": False, "reason": f"the GPS positions span less than {min_span_m:g} m"}
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])   # a rotation, never a mirror (Kabsch)
    R = Vt.T @ D @ U.T
    err = np.linalg.norm((R @ Pc.T).T - Qc, axis=1)
    return {"aligned": True, "rotation_deg": round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 2),
            "gps_rms_m": round(float(np.sqrt((err ** 2).mean())), 2), "gps_max_m": round(float(err.max()), 2), "positions": len(G)}


def write_gpx_kml(gps: list, out_dir: Path, name: str) -> list:
    pts = gps[::max(1, len(gps) // 2000)]      # (t, lat, lon, rel, abs)
    gpx = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<gpx version="1.1" creator="drone360" xmlns="http://www.topografix.com/GPX/1/1">',
           f"<trk><name>{name}</name><trkseg>"]
    gpx += [f'<trkpt lat="{la:.7f}" lon="{lo:.7f}"><ele>{ab:.2f}</ele></trkpt>' for _, la, lo, _, ab in pts]
    gpx += ["</trkseg></trk></gpx>"]
    (out_dir / "flight.gpx").write_text("\n".join(gpx), encoding="utf-8")
    coords = " ".join(f"{lo:.7f},{la:.7f},{ab:.2f}" for _, la, lo, _, ab in pts)
    kml = ('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
           f"<name>{name}</name><Placemark><name>{name}</name><LineString><altitudeMode>absolute</altitudeMode>"
           f"<coordinates>{coords}</coordinates></LineString></Placemark></Document></kml>")
    (out_dir / "flight.kml").write_text(kml, encoding="utf-8")
    return ["flight.gpx", "flight.kml"]


# ---------------------------------------------------------------- main
def build(videos: list, out_dir: Path, name: str, fps: float = 1.0, width: int = 1280, height_fix: bool = False,
          pano: Path | None = None, standalone: bool = False, log=print) -> dict:
    import time
    t_start = time.time()
    videos = [Path(v) for v in videos]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pano").mkdir(exist_ok=True)
    comp = [companions(v) for v in videos]
    # telemetry: from the proxy when there is one (same frames, much smaller file)
    meta_src = [c.get(".LRF", v) for v, c in zip(videos, comp)]
    work = out_dir / "_work"
    tel = extract_telemetry_multi(meta_src, out_dir / "telemetry.csv", work)
    shutil.rmtree(work, ignore_errors=True)
    rows = load_rows(out_dir / "telemetry.csv")
    part_times = [0.0]
    for v in meta_src[:-1]:
        r = capture(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v])
        part_times.append(part_times[-1] + float(r.stdout.strip().split()[0].rstrip(",")))
    log(f"telemetry: {tel['frames']} frames, {tel.get('duration_s')} s, {tel.get('path_length_m')} m "
        f"({time.time() - t_start:.0f} s)")
    enu = local_path(rows["ned"])
    fix = {"applied": False}
    if height_fix:
        enu, fix = close_height(rows["t"], enu)
        log(f"height: {fix}")
    ypr = yaw_pitch_roll(rows["q"])
    speed = np.linalg.norm(rows["vel"], axis=1)

    # 360 pictures
    if pano is not None:
        sources, kind = [Path(pano)], "pano"
    elif all(".LRF" in c for c in comp):
        sources, kind = [c[".LRF"] for c in comp], "lrf"
    else:
        sources, kind = videos, "osv"
    info = video_info(sources[0])
    every = max(1, int(round(info["fps"] / fps)))
    fov, scores = best_fov(sources[0], kind, float(rows["t"][-1]) / len(sources))
    log(f"pictures from {kind} ({sources[0].name}), every {every}th frame, lens field of view {fov:g} deg")
    written, first = [], int(rows["frame"][0])
    for s in sources:                                   # parts of one flight: frame numbers continue
        written += extract_pictures(s, kind, fov, width, every, out_dir / "pano", first)
        first += frame_count(s)
    log(f"{len(written)} pictures ({time.time() - t_start:.0f} s)")

    # one sample per picture: the telemetry record of that very video frame
    fr = rows["frame"]
    samples = []
    for n in written:
        i = int(np.clip(np.searchsorted(fr, n), 0, len(fr) - 1))
        samples.append({"t": round(float(rows["t"][i]), 3), "frame": int(n), "img": f"pano/{n:06d}.jpg",
                        "p": [round(float(v), 3) for v in enu[i]], "yaw": round(float(ypr[i, 0]), 2),
                        "pitch": round(float(ypr[i, 1]), 2), "roll": round(float(ypr[i, 2]), 2),
                        "speed": round(float(speed[i]), 2)})
    step = max(1, len(enu) // 3000)
    path = [[round(float(v), 3) for v in p] + [round(float(tt), 2)] for p, tt in zip(enu[::step], rows["t"][::step])]
    srt = read_srt([c.get(".SRT") for c in comp], part_times) if pano is None else []
    gps = [g for g in srt if abs(g[1]) > 1e-6 or abs(g[2]) > 1e-6]
    files = write_gpx_kml(gps, out_dir, name) if gps else []
    # heights: from the start of the recording, or above the take-off point when the subtitle file gives the
    # drone's own height above take-off at the start
    h0 = float(srt[0][3]) if srt else 0.0
    if srt:
        for s_ in samples:
            s_["p"][2] = round(s_["p"][2] + h0, 3)
        path = [p[:2] + [round(p[2] + h0, 3), p[3]] for p in path]
        enu = enu + np.array([0, 0, h0])
    north = {"aligned": False}
    if gps:
        gt = np.array([g[0] for g in gps])
        for s_ in samples:
            j = int(np.argmin(np.abs(gt - s_["t"])))
            s_["gps"] = [round(gps[j][1], 7), round(gps[j][2], 7)]
        # The telemetry's local frame is not aligned with north (16 deg off on a public sample): with GPS, turn
        # the path (and the headings) so that up on the map is true north.
        north = align_to_gps(samples)
        if north["aligned"]:
            c, s2 = math.cos(math.radians(north["rotation_deg"])), math.sin(math.radians(north["rotation_deg"]))
            rot = lambda e, n: (c * e - s2 * n, s2 * e + c * n)
            for s_ in samples:
                s_["p"][0], s_["p"][1] = (round(v, 3) for v in rot(s_["p"][0], s_["p"][1]))
                s_["yaw"] = round((s_["yaw"] - north["rotation_deg"] + 180) % 360 - 180, 2)
            path = [[round(v, 3) for v in rot(p[0], p[1])] + p[2:] for p in path]
            e2, n2 = rot(enu[:, 0], enu[:, 1]); enu = np.stack([e2, n2, enu[:, 2]], 1)
    summary = {
        "name": name, "source": [v.name for v in videos], "pictures_from": kind, "lens_fov_deg": fov,
        "duration_s": round(float(rows["t"][-1]), 2),
        "path_length_m": round(float(np.linalg.norm(np.diff(enu, axis=0), axis=1).sum()), 1),
        "max_height_m": round(float(enu[:, 2].max()), 2), "min_height_m": round(float(enu[:, 2].min()), 2),
        "max_speed_mps": round(float(speed.max()), 2), "height_fix": fix, "gps_points": len(gps),
        "height_reference": "take-off" if srt else "start of the recording", "north": north,
        "gps_files": files, "pictures": len(samples), "seconds": round(time.time() - t_start, 1),
    }
    data = {"summary": summary, "path": path, "samples": samples}
    (out_dir / "track.json").write_text(json.dumps(data), encoding="utf-8")
    page = (Path(__file__).with_name("web") / "track_viewer.html").read_text(encoding="utf-8")
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    if standalone:
        blobs = "".join(f'<script type="text/plain" data-img="{s["img"]}">'
                        + base64.b64encode((out_dir / s["img"]).read_bytes()).decode() + "</script>\n" for s in samples)
        meta = '<script type="application/json" id="track">' + json.dumps(data).replace("<", "\\u003c") + "</script>\n"
        (out_dir / "track_standalone.html").write_text(page.replace('<script type="module">', meta + blobs + '<script type="module">', 1),
                                                       encoding="utf-8")
    log(f"done in {summary['seconds']} s: {out_dir}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("videos", nargs="+", help=".OSV file(s) of one flight (parts in order), or their .LRF proxies")
    ap.add_argument("--name", help="output name (default: the first file's name)")
    ap.add_argument("--out", help="output folder (default: runs/<name>/track)")
    ap.add_argument("--fps", type=float, default=1.0, help="360 pictures per second of flight (default 1)")
    ap.add_argument("--width", type=int, default=1280, help="picture width in pixels (default 1280; the proxy is 1920)")
    ap.add_argument("--close-height", action="store_true",
                    help="remove a linear height drift when the flight ends where it started (closed spaces)")
    ap.add_argument("--pano", help="use this equirectangular video (e.g. a DJI Studio export) for the pictures")
    ap.add_argument("--no-standalone", action="store_true",
                    help="do not write track_standalone.html (one file with the pictures inside, opened by double-click)")
    ap.add_argument("--open", action="store_true", help="open the viewer in the browser when done")
    a = ap.parse_args(argv)
    name = a.name or Path(a.videos[0]).stem
    if a.out:
        out = Path(a.out)
    else:
        from drone360.common import KIT
        out = KIT / "runs" / name / "track"
    s = build(a.videos, out, name, a.fps, a.width, a.close_height, Path(a.pano) if a.pano else None, not a.no_standalone)
    print(json.dumps(s, indent=1))
    page = out / ("index.html" if a.no_standalone else "track_standalone.html")
    print(f"viewer: {page}")
    if a.open and not a.no_standalone:
        import webbrowser
        webbrowser.open(page.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
