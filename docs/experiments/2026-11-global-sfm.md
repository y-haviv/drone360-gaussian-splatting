# Experiment: global SfM (GLOMAP) instead of COLMAP's incremental mapper (November 2026)

## Question

COLMAP's incremental mapper is the slowest part of the pipeline (garage flight: 47.6 min for 160 frames,
4.6 h for 360 frames). Global SfM (GLOMAP, part of COLMAP 4 as `global_mapper`) estimates all camera poses
at once and is reported to be much faster. Does it give the same model quality on 360-degree crops?

## Setup

Same garage crops as the reference run e6 (160 frames x 8 crops of 960x960, 120 deg field of view), same
training and evaluation (splatfacto, 30 000 iterations, every 10th image held out). COLMAP 4.2.1 (official
Windows CUDA build) next to the pipeline's COLMAP 3.9.1; models are converted to the 3.9.1 format that
nerfstudio reads.

## Results

| Run | Poses | SfM time | Images posed | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| e6 | COLMAP 3.9.1 incremental mapper + refinement | ~66 min | 1279 / 1280 | **27.56** | **0.909** | **0.274** |
| e12 | GLOMAP on the crops as independent images | 16.8 min | 1280 / 1280 | 15.65 | 0.757 | 0.619 |
| e14 | GLOMAP with the 8 crops of a frame as one camera rig | **7.9 min** | 1280 / 1280 | 24.09 | 0.856 | 0.354 |
| e16 | e14 + the pipeline's final COLMAP bundle adjustment | 55 min | 1280 / 1280 | 24.36 | 0.862 | 0.345 |

The e14 time includes feature extraction (40 s) and matching (107 s); COLMAP's 66 min include about 5 min
for the same two steps.

On the 360-frame flight (2880 crops), GLOMAP on independent crops took 2.4 h plus 81 min of refinement
(COLMAP: 4.6 h plus 78 min), and gave the same broken geometry as e12 (not trained).

## Why plain GLOMAP fails on the crops

The 8 crops of a 360 frame come from one panorama: they share one centre and differ only by rotation.
Global SfM first averages rotations and then solves all camera positions from the directions between
matched cameras; for crops of the same frame that direction is undefined (zero baseline). In e12 the crops
of one frame ended up 27 times the frame-to-frame step apart and the orientations were 34 deg off, so the
model broke apart.

COLMAP 4 can model the crops as a camera rig: 8 sensors with fixed relative rotations and no translation
(the documentation names virtual 360-degree rigs as a use case). With the rig (e14) the crops of a frame
stay together (spread 0.003 of the frame step), orientations agree with COLMAP's to 0.4 deg (median) and
positions to 45 cm (median). The start-to-end distance of the path (the drone landed where it took off) is
1.3 m, against 0.13 m with COLMAP.

## Conclusion

The rig model is required for global SfM on 360 crops, and with it the pose step is about 8x faster. The
poses are still less accurate than the incremental mapper's: a 0.4 deg orientation difference is about 2 px
in these crops, and Gaussian Splatting needs sub-pixel poses, so the model loses 3.5 dB. The same happened
with poses from the telemetry ([report](2026-11-telemetry-sfm.md)): fast pose methods have so far traded
accuracy that this application needs. A final COLMAP bundle adjustment on the GLOMAP poses (e16) moves
them a lot (47 min, against 14 min after the incremental mapper) but gains only 0.3 dB, so the difference
is not a matter of refinement. The pipeline keeps COLMAP's incremental mapper. For much longer flights,
where the incremental mapper's time grows fastest, the rig model is the part worth keeping: it is the
correct description of 360 crops for any SfM method.
