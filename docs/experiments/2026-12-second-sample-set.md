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
| lake | - | 2/232 | failed (clear error, no crash) | - | - | ~10 min |

\* the worst indoor view is the moment a person walks through the room: the model (correctly) does not keep a
moving person. \*\* after the automatic retry with denser frames (3% registered at 0.9 s, 100% at 0.6 s).

## Findings

- **Orbit:** works on the first try, the closest match to the telemetry of all flights (0.11 m), and no seam where
  the circle closes, even though COLMAP only matches each image with the next few frames in time.
- **Indoor:** a long multi-pass flight in a small room registers fully and gives a sharp model. COLMAP is the slow
  step here (133 of 190 minutes).
- **Pond climb:** the height is recovered to 5 cm over a 78 m climb (77.38 m from COLMAP vs 77.97 m telemetry).
- **Forest:** the pipeline works without telemetry (the automatic retry saves it), but dense foliage is the
  hardest content for splatting (19.9 dB, the lowest of all flights). Without telemetry the model has no metric
  scale; the web viewer now estimates one from the flight time and an assumed mean speed of 3 m/s and marks
  distances with "≈".
- **Lake:** a limit of the method. The camera is 1-2 m above moving water and the shore is a thin strip 100+ m
  away; structure-from-motion needs static texture and finds none. The run stops with a clear message.
