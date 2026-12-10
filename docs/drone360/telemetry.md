# Drone telemetry (DJI Avata 360)

## Sources

| Source | Readable | Content |
|---|---|---|
| `.OSV` video, "CAM meta" stream | **yes** (protobuf, not encrypted) | per video frame: timestamp, position, velocity, attitude, altitude, ISO, high-rate camera orientation |
| `.SRT` subtitle file | yes | per frame: time, ISO, shutter, GPS (zero indoors), relative altitude |
| `.DAT` flight-log bundle | **no** | DJI internal logs; every entry is encrypted (`.enc`, byte entropy ≈ 8 bits/byte) |

### The encrypted `.DAT` bundle

The `.DAT` file is a bundle of DJI's internal logs for 15 flights (flight controller, flight-controller samples,
camera, system and health logs). Every entry is stored as `*.enc` with a byte entropy of ≈ 8 bits/byte, i.e.
encrypted with a key that DJI does not publish. Open-source readers handle only older, unencrypted `.DAT`
files (DatCon) or a different file type (dji-log-parser, below). Breaking the encryption is not attempted:
it would mean circumventing the vendor's protection, and the data it holds is largely available elsewhere.

### The legitimate route: the flight record

DJI's flight apps also keep a **flight record** per flight (`DJIFlightRecord_*.txt`), on the device used to fly
(the DJI Fly app on a phone, or the goggles / remote controller). Its format has been encrypted since
version 13, but DJI provides a **free developer key** to decode it, and the open-source
[dji-log-parser](https://github.com/lvauvillier/dji-log-parser) reads it with that key. It holds the
aircraft state over time (position from GPS outdoors, height, attitude, velocities, gimbal, battery);
which fields an Avata 360 record actually fills has to be checked on a real file.

What is needed to use it:
1. the `DJIFlightRecord_*.txt` file(s) of the flight, from the device that flew it;
2. a DJI developer account and an app key (free);
3. export it to CSV with dji-log-parser (see its README), then synchronise it with the video by timestamp,
   as for the OSV metadata.

Outdoors, its GPS gives the model an absolute, north-up position, which the OSV metadata cannot (GPS is zero
indoors). For the indoor height drift (below) it is not expected to help: it records the same height estimate.

## Per-frame metadata in the OSV

The metadata stream is decoded with a generic protobuf reader (no schema is published).
The field meanings below were **inferred** from the values and then **confirmed** by comparing the
position with the COLMAP camera path (RMS < 1 m, see below).

| Field | Meaning | Example |
|---|---|---|
| 3.1.1 / 3.1.2 | frame index / device timestamp [µs] | 1 / 140 670 633 (33.37 ms per frame) |
| 3.2.3.1 | ISO | 8000 → 1250 |
| 3.2.11.1 | altitude [m] | |
| 3.4.14.2.1-3 | aircraft position, local frame [m] (x, y, z = −altitude) | |
| 3.4.14.3.1-3 | velocity [m/s] | up to 3.8 m/s |
| 3.4.14.4.1-4 | aircraft attitude quaternion (w, x, y, z) | |
| 3.3.2.1.3.1-4 | ~134 camera-orientation quaternions per frame (high-rate IMU) | |

Because the data is stored per video frame, it is already synchronised with the frames.
Implementation: [`src/drone360/telemetry.py`](../../src/drone360/telemetry.py).

## Validation against COLMAP

For each extracted frame, the camera centre from COLMAP (the mean of its 8 crops, which share one centre) is
paired with the telemetry position at the same video time. A similarity transform (scale, rotation,
translation; Umeyama) aligns the two paths. The telemetry's north-east-up axes are first reordered to
east-north-up, a right-handed frame like COLMAP's: a rotation cannot map a left-handed frame onto a right-handed
one, and the fit would then mirror one axis (on a nearly level flight, the height).

| Garage flight | Value |
|---|---|
| RMS position difference | **0.44 m** over a 175 m path |
| Scale | 7.38 m per COLMAP unit → the model can be expressed in metres |
| Time offset | < 1 frame interval: clocks agree |

![COLMAP vs telemetry](../images/drone360_colmap_vs_telemetry.png)

![Telemetry](../images/drone360_telemetry.png)

## Height drift

Splitting the difference by axis shows that the largest part is height:

| Garage flight | RMS |
|---|---|
| x (north) | 0.22 m |
| y (east) | 0.14 m |
| **height** | **0.35 m** |

![Height: telemetry vs COLMAP](../images/drone360_height_drift.png)

*Top: height relative to take-off from two telemetry sources (OSV position and OSV altitude, which agree with
each other and with the SRT relative altitude) and from COLMAP. Middle: COLMAP minus telemetry per axis.
Bottom: the drone's vertical velocity.*

Findings:

- The drone **landed where it took off** (0.4 m apart horizontally). The **COLMAP height returns to its
  start value (within 0.03 m)**, while **every telemetry height source ends 1.3–1.4 m below the start**.
  So the drift is in the telemetry, not in the reconstruction.
- In the telemetry the height changes in **short steps** (vertical-velocity spikes of 0.2–1 m/s lasting
  < 1 s) instead of smooth motion. After the first 25 s it only steps **down**; the slow climbs that COLMAP
  shows around 55–85 s and 100–128 s never appear.
- This matches the hypothesis that climbs are missed while descents are recorded, which accumulates a height
  offset. A likely cause is the drone's indoor height estimate (barometer and/or downward sensors in a closed
  garage, possibly affected by the cars below the path); this has not been verified.

Consequences for the pipeline:

- The comparison now reports horizontal and vertical RMS separately (`rms_horizontal_m`, `rms_vertical_m`)
  and the height closure of both sources, and draws `figures/height_vs_colmap.png`.
- Indoors, the telemetry is reliable for horizontal position and scale, but its height should not be used as
  ground truth (nor as a hard SfM prior).
