"""Per-frame telemetry from DJI 360 video files (.OSV / .MP4 / .LRF) and comparison with COLMAP.

DJI stores a "CAM meta" data track next to the video: one protobuf message per frame
(schema dvtm_AVATA360.proto, not published, not encrypted). It is decoded here with a
schema-less protobuf reader. Field meanings were inferred from the values and confirmed for
the position fields by comparing with the COLMAP camera path (RMS < 1 m on the garage flight):

    3.1.1          frame index
    3.1.2          device timestamp [us]
    3.2.3.1        ISO
    3.2.11.1       absolute altitude [m]
    3.4.14.2.1-3   aircraft position, local frame [m]   (x, y, z = -altitude)
    3.4.14.3.1-3   velocity [m/s]
    3.4.14.4.1-4   aircraft attitude quaternion (w, x, y, z)
"""
from __future__ import annotations

import csv
import json
import math
import re
import struct
from pathlib import Path

import numpy as np

from drone360.common import capture, ffmpeg_bin_dir

FIELDS = {
    "frame": ".3.1.1", "t_us": ".3.1.2", "iso": ".3.2.3.1", "alt_abs": ".3.2.11.1",
    "pos_x": ".3.4.14.2.1", "pos_y": ".3.4.14.2.2", "pos_z": ".3.4.14.2.3",
    "vel_x": ".3.4.14.3.1", "vel_y": ".3.4.14.3.2", "vel_z": ".3.4.14.3.3",
    "att_w": ".3.4.14.4.1", "att_x": ".3.4.14.4.2", "att_y": ".3.4.14.4.3", "att_z": ".3.4.14.4.4",
}


# ---------------------------------------------------------------- protobuf (schema-less)
def _varint(b: bytes, i: int):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


def _walk(b: bytes, depth: int, path: str, out: list) -> bool:
    i = 0
    try:
        while i < len(b):
            key, i = _varint(b, i)
            f, wt = key >> 3, key & 7
            if f == 0:
                return False
            p = f"{path}.{f}"
            if wt == 0:
                v, i = _varint(b, i)
                out.append((p, v))
            elif wt == 1:
                out.append((p, struct.unpack("<d", b[i:i + 8])[0]))
                i += 8
            elif wt == 5:
                out.append((p, struct.unpack("<f", b[i:i + 4])[0]))
                i += 4
            elif wt == 2:
                n, i = _varint(b, i)
                sub = b[i:i + n]
                i += n
                if i > len(b):
                    return False
                tmp: list = []
                if depth < 7 and n > 0 and _walk(sub, depth + 1, p, tmp):
                    out.extend(tmp)
                else:
                    out.append((p, None))
            else:
                return False
        return True
    except (IndexError, struct.error):
        return False


# ---------------------------------------------------------------- extraction
def find_meta_stream(video: Path) -> int | None:
    r = capture(["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type:stream_tags=handler_name",
                 "-of", "json", video])
    try:
        streams = json.loads(r.stdout).get("streams", [])
    except json.JSONDecodeError:
        return None
    for s in streams:
        if s.get("codec_type") == "data" and "CAM meta" in (s.get("tags", {}).get("handler_name") or ""):
            return int(s["index"])
    return None


def extract_telemetry(video: Path, out_csv: Path, work: Path) -> dict:
    """Decode the per-frame metadata of a DJI video into a CSV. Returns a small summary dict."""
    video, work = Path(video), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    idx = find_meta_stream(video)
    if idx is None:
        raise RuntimeError(f"no 'CAM meta' track found in {video.name} (not a DJI file with embedded metadata?)")
    raw = work / "cam_meta.bin"
    r = capture(["ffmpeg", "-v", "error", "-y", "-i", video, "-map", f"0:{idx}", "-c", "copy", "-f", "data", raw])
    if r.returncode != 0 or not raw.exists():
        raise RuntimeError(f"ffmpeg could not extract the metadata track: {r.stderr[-500:]}")
    r = capture(["ffprobe", "-v", "error", "-select_streams", str(idx), "-show_entries", "packet=size",
                 "-of", "csv=p=0", video])
    sizes = [int(x.split(",")[0]) for x in r.stdout.split() if x.strip()]
    data = raw.read_bytes()
    if sum(sizes) != len(data):
        raise RuntimeError(f"packet sizes ({sum(sizes)} B) do not match the extracted track ({len(data)} B)")
    rows, offs = [], 0
    for k, n in enumerate(sizes):
        msg = data[offs:offs + n]
        offs += n
        out: list = []
        _walk(msg, 0, "", out)
        first: dict = {}
        for p, v in out:
            first.setdefault(p, v)
        row = {name: first.get(p) for name, p in FIELDS.items()}
        if row["frame"] is None or row["t_us"] is None:   # header packet / unknown layout
            continue
        rows.append(row)
    if not rows:
        raise RuntimeError("metadata track decoded, but no per-frame records with the expected fields")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows(rows)
    raw.unlink(missing_ok=True)
    with_pos = [r for r in rows if r["pos_x"] is not None]
    summary = {"frames": len(rows), "frames_with_position": len(with_pos)}
    if with_pos:
        x = np.array([[r["pos_x"], r["pos_y"]] for r in with_pos], float)
        t = np.array([r["t_us"] for r in with_pos], float) / 1e6
        summary.update({
            "duration_s": round(float(t[-1] - t[0]), 2),
            "path_length_m": round(float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()), 1),
            "start_end_distance_m": round(float(np.linalg.norm(x[-1] - x[0])), 2),
        })
    return summary


def extract_telemetry_multi(videos, out_csv: Path, work: Path) -> dict:
    """One flight recorded as several files (DJI starts a new file at about 4 GB, so a 5-minute 360 flight is
    usually 2 files). Decodes each file and joins them into one CSV on one time line: each part's clock starts
    where the previous part's video ended, and frame numbers continue, matching the joined video that
    DJI Studio exports when the parts are placed one after another on its timeline."""
    videos = [Path(v) for v in videos]
    if len(videos) == 1:
        return extract_telemetry(videos[0], out_csv, work)
    all_rows, t_base, f_base, t0 = [], 0, 0, None
    for i, v in enumerate(videos):
        part_csv = Path(work) / f"part_{i + 1}.csv"
        extract_telemetry(v, part_csv, Path(work) / f"part_{i + 1}")
        rows = list(csv.DictReader(open(part_csv, encoding="utf-8")))
        first_t = int(rows[0]["t_us"])
        if t0 is None:
            t0 = first_t
        for r in rows:
            r["t_us"] = str(t0 + t_base + int(r["t_us"]) - first_t)
            r["frame"] = str(f_base + int(r["frame"]))
        all_rows += rows
        r = capture(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v])
        t_base += int(round(float(r.stdout.strip().split()[0].rstrip(",")) * 1e6))
        f_base = int(all_rows[-1]["frame"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows(all_rows)
    with_pos = [r for r in all_rows if r["pos_x"]]
    summary = {"files": len(videos), "frames": len(all_rows), "frames_with_position": len(with_pos)}
    if with_pos:
        x = np.array([[float(r["pos_x"]), float(r["pos_y"])] for r in with_pos])
        t = np.array([int(r["t_us"]) for r in with_pos], float) / 1e6
        summary.update({
            "duration_s": round(float(t[-1] - t[0]), 2),
            "path_length_m": round(float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()), 1),
            "start_end_distance_m": round(float(np.linalg.norm(x[-1] - x[0])), 2),
        })
    return summary


def load_telemetry(csv_path: Path):
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r["pos_x"]]
    t0 = int(rows[0]["t_us"])
    t = np.array([(int(r["t_us"]) - t0) / 1e6 for r in rows])
    X = np.array([[float(r["pos_x"]), float(r["pos_y"]), -float(r["pos_z"])] for r in rows])
    V = np.array([[float(r["vel_x"] or 0), float(r["vel_y"] or 0)] for r in rows])
    return t, X, V


# ---------------------------------------------------------------- comparison with COLMAP
def colmap_frame_centres(transforms_json: Path, crops_per_frame: int):
    """Camera centre per 360 frame = mean of its perspective crops (nerfstudio names them in order)."""
    t = json.loads(Path(transforms_json).read_text(encoding="utf-8"))
    groups: dict = {}
    for fr in t["frames"]:
        m = re.search(r"(\d+)", Path(fr["file_path"]).stem)
        if not m:
            continue
        k = (int(m.group(1)) - 1) // crops_per_frame + 1
        groups.setdefault(k, []).append(np.array(fr["transform_matrix"], float)[:3, 3])
    ks = sorted(groups)
    return np.array(ks), np.array([np.mean(groups[k], axis=0) for k in ks])


def _umeyama(A, B):
    """Similarity transform B ~ s R A + t. Returns s, R, t, residuals."""
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / A0.var(0).sum()
    t = mb - s * R @ ma
    res = np.linalg.norm(B - (s * (R @ A.T).T + t), axis=1)
    return s, R, t, res


def compare(transforms_json: Path, telemetry_csv: Path, frames_fps: float, crops_per_frame: int,
            figure_path: Path | None = None) -> dict:
    ks, P = colmap_frame_centres(transforms_json, crops_per_frame)
    t, X, _ = load_telemetry(telemetry_csv)
    if len(ks) < 4:
        raise RuntimeError("too few registered frames to compare")

    # X is (north, east, up): a left-handed frame, while COLMAP's is right-handed. A rotation cannot map one onto
    # the other, so a fit in X must mirror one axis, and on a nearly level flight it mirrors the height (the
    # residual barely changes). The fit is therefore made in (east, north, up), which is right-handed; the
    # aligned positions are turned back to (north, east, up) for the results and the figures.
    XE = X[:, [1, 0, 2]]

    def at(ts):
        return np.c_[[np.interp(ts, t, XE[:, i]) for i in range(3)]].T

    t_frames = (ks - 1) / frames_fps          # time of each extracted frame in the video
    best = None
    for off in np.arange(-3.0, 3.0001, 0.05):
        s, R, tr, res = _umeyama(P, at(t_frames + off))
        rms = float(np.sqrt((res ** 2).mean()))
        if best is None or rms < best["rms"]:
            best = {"rms": rms, "off": float(off), "s": float(s), "R": R, "t": tr, "res": res}
    res = best["res"]
    result = {
        "frames_compared": int(len(ks)),
        "rms_m": round(best["rms"], 3),
        "median_m": round(float(np.median(res)), 3),
        "max_m": round(float(res.max()), 3),
        "scale_m_per_colmap_unit": round(best["s"], 4),
        "time_offset_s": round(best["off"], 2),
        "time_offset_note": "includes the frame-sampling phase of the ffmpeg fps filter (about half a sampling interval)",
        "telemetry_path_length_m": round(float(np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1).sum()), 1),
    }
    # Split the difference into horizontal and vertical parts. Indoors the drone's height estimate can drift
    # (garage flight: it ends 1.4 m below the take-off point although the drone landed where it took off),
    # while the horizontal position agrees with COLMAP to ~0.2 m.
    A = ((best["s"] * (best["R"] @ P.T).T) + best["t"])[:, [1, 0, 2]]
    B = at(t_frames + best["off"])[:, [1, 0, 2]]
    d = A - B
    result["rms_horizontal_m"] = round(float(np.sqrt((np.linalg.norm(d[:, :2], axis=1) ** 2).mean())), 3)
    result["rms_vertical_m"] = round(float(np.sqrt((d[:, 2] ** 2).mean())), 3)
    result["height_closure_telemetry_m"] = round(float(X[-1, 2] - X[0, 2]), 2)
    result["height_closure_colmap_m"] = round(float(A[-1, 2] - A[0, 2]), 2)
    result["start_end_distance_m"] = round(float(np.linalg.norm(X[-1, :2] - X[0, :2])), 2)
    if figure_path:
        height_figure(t, X, t_frames + best["off"], A, Path(figure_path).with_name("height_vs_colmap.png"))
    if figure_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.plot(X[:, 1], X[:, 0], "-", color="0.6", lw=2, label="Drone telemetry (video metadata)")
        sc = ax.scatter(A[:, 1], A[:, 0], c=res, cmap="plasma", s=28, zorder=3, label="COLMAP camera positions (aligned)")
        plt.colorbar(sc, ax=ax, label="difference [m]", shrink=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("y [m]")
        ax.set_ylabel("x [m]")
        ax.set_title(f"COLMAP vs telemetry: RMS {best['rms']:.2f} m, scale {best['s']:.2f} m/unit")
        ax.legend(loc="best", fontsize=9)
        plt.tight_layout()
        Path(figure_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(figure_path, dpi=110)
        plt.close(fig)
    return result


def height_figure(t, X, t_frames, A, figure_path: Path) -> None:
    """Height over time: telemetry vs the aligned COLMAP camera centres, and their difference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h0 = X[0, 2]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax[0].plot(t, X[:, 2] - h0, lw=1.5, label="telemetry height")
    ax[0].plot(t_frames, A[:, 2] - h0, "o", ms=4, label="COLMAP camera height (aligned)")
    ax[0].set_ylabel("height vs take-off [m]")
    ax[0].set_title("Height: telemetry vs COLMAP")
    ax[0].legend(fontsize=9)
    Bz = np.interp(t_frames, t, X[:, 2])
    ax[1].plot(t_frames, A[:, 2] - Bz, lw=2, color="tab:green")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("COLMAP - telemetry [m]")
    ax[1].set_xlabel("video time [s]")
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    Path(figure_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_path, dpi=110)
    plt.close(fig)


def telemetry_figure(telemetry_csv: Path, figure_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, X, V = load_telemetry(telemetry_csv)
    sp = np.linalg.norm(V, axis=1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    sc = ax[0].scatter(X[:, 1], X[:, 0], c=t, s=3, cmap="viridis")
    ax[0].plot(X[0, 1], X[0, 0], "go", ms=9, label="start")
    ax[0].plot(X[-1, 1], X[-1, 0], "rx", ms=10, label="end")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("y [m]")
    ax[0].set_ylabel("x [m]")
    ax[0].set_title("Flight path (top view)")
    ax[0].legend()
    plt.colorbar(sc, ax=ax[0], label="time [s]")
    ax[1].plot(t, sp)
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("horizontal speed [m/s]")
    ax[1].set_title("Speed")
    ax[2].plot(t, X[:, 2] - X[0, 2])
    ax[2].set_xlabel("time [s]")
    ax[2].set_ylabel("height vs take-off [m]")
    ax[2].set_title("Height")
    plt.tight_layout()
    Path(figure_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_path, dpi=110)
    plt.close(fig)
