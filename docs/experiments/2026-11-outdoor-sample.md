# Experiment: outdoor flights from another pilot (November 2026)

## Goal

All earlier experiments used one flight (the underground garage). To check that the pipeline is general and
not tuned to that flight, it was run unchanged on three different flights: another DJI Avata 360, another
pilot, outdoors, in daylight and with GPS.

## Data

Public DJI Avata 360 sample footage (original `.OSV` files with their `.SRT` and `.LRF` files), shared online
by a reviewer of the drone in a public folder:
[DJI Avata 360 Sample Footage](https://drive.google.com/drive/folders/1kaIbZq3M-y70Jt3aEXTKlUVyILAI93le).
The footage is not ours and is not redistributed here; the images below are renders and
held-out frames from it, used for this academic project.

| Clip | Length | Flight |
|---|---|---|
| `_0002` | 41 s | straight line, 173 m, ~54 m above the take-off point, over an industrial area, a canal and houses |
| `_0001` | 50 s | straight line, 194 m, ~107 m above the take-off point, over a residential area |
| `_0003` | 46 s | vertical climb from 8 m to 119 m above a canal and a car park |

Each clip was exported in DJI Studio with the settings in [the export guide](../drone360/dji-studio-export.md)
(panorama, 3840x1920, 30 fps). Nothing in the pipeline was changed for them. Every clip was run twice: with the
default frame spacing (one frame every 1.8 s) and with one frame every 0.9 s (the best setting on the garage).

## Summary

| Clip | Run | Frames | Images registered | Held-out PSNR / SSIM / LPIPS | Worst / median view | Path vs telemetry (RMS) | Total time |
|---|---|---|---|---|---|---|---|
| _0002 (54 m) | s1, 1.8 s | 23 | 184/184 | 31.40 / 0.900 / 0.166 | 19.5 / 32.6 dB | 0.52 m (vertical 0.06 m) | 69 min |
| _0002 (54 m) | **s2, 0.9 s** | 46 | 368/368 | **35.08 / 0.952 / 0.118** | 32.3 / 35.1 dB | **0.10 m** (vertical 0.04 m) | 67 min |
| _0001 (107 m) | **s5, 1.8 s, retried at 1.2 s** * | 42 | 336/336 | **35.85 / 0.958 / 0.089** | 32.4 / 35.8 dB | **0.21 m** (vertical 0.04 m) | 90 min |
| _0001 (107 m) | s3, 0.9 s, retried at 0.6 s * | 84 | 672/672 | 34.64 / 0.947 / 0.097 | 27.3 / 34.4 dB | 1.15 m (one 4.5 m jump) | 231 min |
| _0003 (climb) | s6, 1.8 s | 26 | 208/208 | 28.65 / 0.858 / 0.170 | 21.3 / 29.2 dB | 2.52 m (vertical 0.65 m) | 48 min |
| _0003 (climb) | **s4, 0.9 s** | 52 | 416/416 | **31.98 / 0.923 / 0.126** | 21.6 / 31.9 dB | **0.25 m** (vertical 0.08 m) | 80 min |
| garage | e6 | 160 | 1279/1280 | 27.56 / 0.909 / 0.274 | 20.9 / 27.4 dB | 0.43 m (vertical 0.37 m) | 110 min |

The best run of each clip is in bold; the sections below show it.

\* On clip `_0001` the first COLMAP attempt broke into pieces at both spacings (5.8% of the images in the
largest model at 1.8 s, 24.6% at 0.9 s). The pipeline's automatic retry with denser frames (used when fewer
than 90% of the images register) then registered every image both times.

The held-out images are every 10th image of each run, so PSNR between runs with different frames is an
approximate comparison; the agreement with the GPS path does not depend on the frames and is the cleaner one.

## Clip _0002: straight line at ~54 m

<p align="center">
  <img src="../images/drone360_outdoor_0002_flythrough.gif" width="400" alt="Fly-through rendered from the model of clip 0002">
  <br><em>Rendered from the trained model (run s2) along the flight path, camera tilted 30° down.</em>
</p>

| Real vs rendered held-out views (best, median, worst) | Flight path: COLMAP vs telemetry |
|---|---|
| <img src="../images/drone360_outdoor_0002_eval_comparison.jpg" width="380"> | <img src="../images/drone360_outdoor_0002_colmap_vs_telemetry.png" width="380"> |

- Every image registered on the first COLMAP attempt at both spacings.
- One frame every 0.9 s instead of 1.8 s: +3.7 dB, worst view 19.5 -> 32.3 dB, path 0.52 -> 0.11 m from GPS.

## Clip _0001: straight line at ~107 m

<p align="center">
  <img src="../images/drone360_outdoor_0001_flythrough.gif" width="400" alt="Fly-through rendered from the model of clip 0001">
  <br><em>Rendered from the trained model (run s5) along the flight path, camera tilted 30° down.</em>
</p>

| Real vs rendered held-out views (run s5) | Flight path: COLMAP vs telemetry (run s5) |
|---|---|
| <img src="../images/drone360_outdoor_0001_eval_comparison.jpg" width="380"> | <img src="../images/drone360_outdoor_0001_colmap_vs_telemetry.png" width="380"> |

- The hardest clip for pose estimation: high above a residential area whose streets and roofs repeat. The first
  COLMAP attempt split the flight into several pieces at both spacings; the automatic retry joined them.
- Denser was not better here. The run that ended at 0.6 s kept a weak link where its first attempt had split:
  a 4.5 m jump in the middle of the path (below). The run that ended at 1.2 s is better in every measure and
  took 90 instead of 231 minutes.

<p align="center">
  <img src="../images/drone360_outdoor_0001_dense_colmap_vs_telemetry.png" width="380" alt="COLMAP vs telemetry for the dense run of clip 0001, with a jump mid-path">
  <br><em>Run s3 (0.6 s after retry): one connected path, but with a 4.5 m jump where the first attempt had split.</em>
</p>

## Clip _0003: vertical climb from 8 m to 119 m

<p align="center">
  <img src="../images/drone360_outdoor_0003_flythrough.gif" width="400" alt="Fly-through rendered from the model of clip 0003">
  <br><em>Rendered from the trained model (run s4) during the climb, camera level in one fixed direction, tilted 30° down.</em>
</p>

| Real vs rendered held-out views | Height: COLMAP vs telemetry |
|---|---|
| <img src="../images/drone360_outdoor_0003_eval_comparison.jpg" width="380"> | <img src="../images/drone360_outdoor_0003_height_vs_colmap.png" width="380"> |

- A different motion from everything before: straight up, with almost no horizontal movement. Every image
  registered on the first attempt at both spacings.
- The reconstructed height follows the GPS height to 8 cm over the 111 m climb (run s4).
- One frame every 0.9 s instead of 1.8 s: +3.3 dB and 2.52 -> 0.25 m from GPS.

## Findings

- **The pipeline is not specific to the garage.** All three flights ran end to end without changes, and every
  image was registered in every run.
- **One frame every 0.9 s is a good default for these flights.** It clearly beats 1.8 s on the 54 m line and
  on the vertical climb, as on the garage.
- **The automatic retry matters.** On the high line COLMAP's first attempt broke into pieces twice; the retry
  recovered all images both times.
- **Denser is not always better after a failed start.** The dense model of clip `_0001` kept a weak link where
  its first attempt had split.
- **Height agrees outdoors.** The vertical difference between the COLMAP path and the telemetry is 4-8 cm on
  the good runs, against ~0.35 m in the garage. This supports the earlier finding that the garage's height error
  comes from the drone's height estimate indoors, not from the pipeline
  ([height drift](../drone360/telemetry.md#height-drift)).
- **The PSNR is not directly comparable with the garage.** About half of every crop is sky, which is smooth
  and easy to reproduce, so the outdoor numbers are higher partly because of the scene.
- **Pose estimation is the slowest and least predictable step**: 11-56 min when the first attempt works,
  up to about 3 hours when it has to be retried with many frames.

## Problems the new flights revealed (fixed)

| Problem | Cause | Fix |
|---|---|---|
| Browser export failed while building the overview model | the overview kept only Gaussians up to 3 m below and 8 m around the path (garage values); outdoors the ground is far below and nothing was left | the floor and radius now follow the flight height above the ground, measured in the model (the densest layer below the path), with a floor margin that grows with that height because outdoor ground is not flat; an empty overview is skipped; the garage output is unchanged (identical files) |
| The browser viewer drew almost nothing | the viewer library sorts by depth in 32-bit integers (positions x 1000); outdoors the sky is placed kilometres away and the values overflow | the viewer sorts in floating point (`integerBasedSort: false`); the garage looks the same |
| The overview of the vertical climb showed only a small area | the overview radius followed the lowest point of the path (8 m above the ground) | the radius follows the highest point of the path; the garage output is unchanged |
| In the vertical climb the viewer looked straight up at the sky | the first-person and chase views look along the path, which here goes straight up | where the path is steeper than 45° the view stays level, facing one fixed direction; elsewhere the view is unchanged |

Tests for the outdoor overview (flat ground, uneven ground, a vertical climb) were added to
`tests/test_web_export.py`; each fails with the code before its fix. `drone360.flythrough` got a `--pitch` option
(view tilted down) for flights high above the ground; the default (0) keeps the garage video as it was.

## Remaining

- Away from the path the outdoor models show the same limit as the garage: they are sharp along the flight line.
- A possible improvement: when the first COLMAP attempt breaks into pieces, also try a sparser spacing, not
  only a denser one, and keep the result that agrees best with the telemetry.
