# Experiment: a second set of sample flights (December 2026)

## Goal

The first outdoor set ([2026-11-outdoor-sample](2026-11-outdoor-sample.md)) had only straight lines and a climb.
This set adds the flight shapes and scenes that were missing: a full orbit, an indoor flight with several passes,
a forest without telemetry and a flight over a lake. The pipeline was run unchanged on each of them.

## Data

Public DJI Avata 360 sample footage (6 original `.OSV` files, 7.7 GB), from a public relay of a shared sample
folder: [Avata 360 OSV samples](https://github.com/Alex-Qiong/osv-relay/releases/tag/osv-avata360-v1). All six
files matched the published SHA-256 checksums. The footage is not ours and is not redistributed here; the images
below are renders and held-out frames from it, used for this academic project.

The flight shape of each file was read from its telemetry before anything was exported:

| Clip | Flight | Used |
|---|---|---|
| `_0033` | full orbit, radius 33 m, constant height, over a road, a stream and open ground | yes |
| `_0077` | indoor (a studio), 2.5 min, several passes back and forth in a 15 x 10 m room | yes |
| `_0026` (Feb.) | vertical climb of 78 m above a pond | yes |
| forest clip (Dec.) | low flight along a forest path, 14 s, no telemetry in the file | yes |
| lake clip (Dec.) | low flight over open water | yes |
| `_0068` | hovering in place, 13 s | no (no motion) |

Export and frame spacing as in the first set (panorama 3840x1920, one frame every 0.9 s).

## Summary

| Clip | Frames | Images registered | Held-out PSNR / SSIM / LPIPS | Worst view | Path vs telemetry (RMS) | Total time |
|---|---|---|---|---|---|---|
| orbit `_0033` | 40 | 320/320 | 30.19 / 0.912 / 0.149 | 28.0 dB | 0.11 m (max 0.22 m) | 55 min |
| indoor `_0077` | 174 | 1390/1392 | 27.69 / 0.915 / 0.142 | 18.8 dB * | 0.17 m | 190 min |
| pond climb `_0026` | 59 | 472/472 | 30.09 / 0.867 / 0.217 | 20.9 dB | 0.55 m (vertical 0.05 m) | 65 min |
| forest | 24 ** | 192/192 | 19.89 / 0.605 / 0.285 | 17.7 dB | - (no telemetry) | 79 min |
| forest, denser | 72 *** | 576/576 | **24.13 / 0.803 / 0.174** | 22.0 dB | - (no telemetry) | 125 min |
| lake | - | 2/232 | failed (clear error, no crash) | - | - | ~10 min |

\* the worst indoor view is the moment a person walks through the room: the model (correctly) does not keep a
moving person. \*\* after the automatic retry with denser frames (3% registered at 0.9 s, 100% at 0.6 s).
\*\*\* run with `--every 0.3`, retried automatically at 0.2 s (0.8% registered at 0.3 s). Adding scale regularization
to this run changed nothing (24.08 dB).

## Images

| Orbit `_0033` | Indoor `_0077` | Pond climb `_0026` | Forest |
|---|---|---|---|
| <img src="../images/drone360_sample2_orbit.gif" width="200"> | <img src="../images/drone360_sample2_indoor.gif" width="200"> | <img src="../images/drone360_sample2_pond_climb.gif" width="200"> | <img src="../images/drone360_sample2_forest.gif" width="200"> |

Fly-throughs rendered from the trained models.

**Orbit: real held-out images vs model renders, and the camera path vs telemetry.** The worst view shows the
limit of a static model: moving cars are smeared or dropped.

<img src="../images/drone360_sample2_orbit_eval_comparison.jpg" width="430"> <img src="../images/drone360_sample2_orbit_colmap_vs_telemetry.png" width="400">

**Indoor: real vs render** (best and median view; the worst view, where a person walks through the room, is
not shown).

<img src="../images/drone360_sample2_indoor_eval_comparison.jpg" width="500">

**Pond climb: real vs render, and the height from COLMAP vs telemetry over the 78 m climb.**

<img src="../images/drone360_sample2_pond_eval_comparison.jpg" width="430"> <img src="../images/drone360_sample2_pond_height_vs_colmap.png" width="420">

## Findings

- **Orbit:** works on the first try, the closest match to the telemetry of all flights (0.11 m), and no seam where
  the circle closes, even though COLMAP only matches each image with the next few frames in time.
- **Indoor:** a long multi-pass flight in a small room registers fully and gives a sharp model. COLMAP is the slow
  step here (133 of 190 minutes).
- **Pond climb:** the height is recovered to 5 cm over a 78 m climb (77.38 m from COLMAP vs 77.97 m telemetry).
- **Forest:** the pipeline works without telemetry (the automatic retry saves it), but dense foliage close to
  the camera is the hardest case: with 24 frames (0.6 s) the model reaches only 19.9 dB. The vegetation is 1-3 m
  away, so neighbouring frames overlap little: 0.3 s still registers under 1% of the images, 0.2 s registers all
  of them. With 72 frames the same clip gives **24.1 dB** (SSIM 0.61 -> 0.80, worst view 17.7 -> 22.0 dB) and
  fewer Gaussians (1.48M -> 1.15M). Very short clips of close foliage need very dense frames.

  <img src="../images/drone360_sample2_forest_before_after.jpg" width="520">
 Without telemetry the model has no metric
  scale; the web viewer now estimates one from the flight time and an assumed mean speed of 3 m/s and marks
  distances with "≈".
- **Lake:** a limit of the method. The camera is 1-2 m above moving water and the shore is a thin strip 100+ m
  away; structure-from-motion needs static texture and finds none. The run stops with a clear message.
