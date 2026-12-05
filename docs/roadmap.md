# Roadmap

Current focus: a better-looking model that can be explored freely, not only along the flight path.

## Model quality and free navigation

| Item | Status |
|---|---|
| Viewer that opens on the flight path, with first-person controls; single-file version for sharing | **done** (`web.bat`, `web_export --standalone`) |
| Viewer: key guide, overview from above (ceiling cut away), START / END markers | **done** |
| Higher-resolution crops (currently 960x960 from a 3840x1920 panorama) | idea |
| More frames | **done**: 2x frames gives +1–2 dB near the path; 4.5x gives no further gain ([report](experiments/2026-11-offpath-quality.md)) |
| Adaptive keyframe selection (overlap- and sharpness-based) | idea |
| Exposure compensation, pose refinement, anti-aliasing | tried: no gain away from the path |
| Floaters off the path: exposure compensation, pruning Gaussians few views rely on (`drone360.prune`) | tried: fewer weak Gaussians, visible floaters remain ([report](experiments/2026-11-floaters.md)) |
| Larger splatfacto configuration, scale regularisation | tried: no gain away from the path |
| Depth / normal priors from a monocular depth network | idea |
| Masking what moves with the camera (operator, rig) before SfM and training: a `masks/` folder per run | **done**: on a handheld 360 dataset the camera path error fell from 0.53 m to 0.04 m RMS (`drone360.masks`) |
| Collision map: walls solid when flying freely in the viewer (`X`), obstacles shown (`B`) | **done** (`drone360.collision`, written by `web_export`) |
| Each change measured before/after on the same data and documented in `docs/experiments/` | ongoing |

## Telemetry

| Item | Status |
|---|---|
| Explain the height drift between COLMAP and telemetry | **done**: the drift is in the telemetry height (see [telemetry](drone360/telemetry.md#height-drift)) |
| Poses from telemetry instead of COLMAP's mapper | tried: 3x faster pose step but -2.6 dB PSNR, not adopted ([report](experiments/2026-11-telemetry-sfm.md)) |
| Global SfM (GLOMAP, COLMAP 4) | tried: needs the 8 crops as a camera rig; 8x faster pose step but -3.5 dB PSNR, not adopted ([report](experiments/2026-11-global-sfm.md)) |
| Telemetry to choose image pairs for matching (spatial / loop closure), rig-aware bundle adjustment | idea |
| Fast flight track without a model: path + 360 view at every point, GPS export, north alignment (`drone360.track`) | **done**: under a minute per flight; path within 0.13-0.44 m RMS of GPS ([track](drone360/track.md)) |
| Decode the DJI Fly flight record (`DJIFlightRecord_*.txt`) with dji-log-parser | planned, needs the files |

## Data

| Item | Status |
|---|---|
| Longer flight of a building, inside and outside, one combined map | waiting for data |
| Flight pattern with several heights / parallel passes over the same area | recommended for the next flight: the main limit found so far |
