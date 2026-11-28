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
| Larger splatfacto configuration, scale regularisation | tried: no gain away from the path |
| Depth / normal priors from a monocular depth network | idea |
| Masking moving people before training | idea |
| Each change measured before/after on the same data and documented in `docs/experiments/` | ongoing |

## Telemetry

| Item | Status |
|---|---|
| Explain the height drift between COLMAP and telemetry | **done**: the drift is in the telemetry height (see [telemetry](drone360/telemetry.md#height-drift)) |
| Use telemetry horizontal position as SfM priors (not the height, indoors) | idea |
| Decode the DJI Fly flight record (`DJIFlightRecord_*.txt`) with dji-log-parser | planned, needs the files |

## Data

| Item | Status |
|---|---|
| Longer flight of a building, inside and outside, one combined map | waiting for data |

## Platform

| Item | Status |
|---|---|
| Linux version of the `drone360` setup | if needed |
