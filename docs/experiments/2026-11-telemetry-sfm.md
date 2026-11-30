# Experiment: camera poses from telemetry instead of COLMAP's mapper (November 2026)

## Question

COLMAP's incremental mapper is the slowest step of the pipeline, and its time grows faster than the number of
images (garage flight: about 1 h for 160 frames, 4.6 h for 360 frames). The drone records its position for
every video frame. Can the telemetry replace most of the mapper's work without losing model quality?

## A property of the DJI Studio panorama

The exported panorama is locked to the world orientation, not to the drone. Over the whole garage flight the
orientation of each of the 8 perspective crops changed by less than 2.5 degrees, while the drone itself turned
through 360 degrees. So every crop has a known, fixed orientation, and only the positions are unknown.

## Method (tried)

1. COLMAP's mapper on a short window of the flight only (30 frames, 240 crops, chosen where the telemetry
   path spreads most), as a bootstrap: crop orientations, camera intrinsics, and the similarity transform and
   time offset between telemetry and COLMAP (Umeyama alignment).
2. A pose for every image from the telemetry position and the crop orientation.
3. COLMAP `point_triangulator` with these poses, then `bundle_adjuster` for poses, points and intrinsics.
4. Images left with few points (the indoor height telemetry jumps in steps) re-registered from the images
   (`image_registrator`), triangulated and adjusted again.
5. Variant: the 8 crops of each frame forced back to one centre and fixed relative rotations (rig constraint).

Same frames, images and feature matches as the COLMAP run (e2/e6), same training and evaluation (every 10th
image held out).

## Results

| Run | Poses | SfM time | Images posed | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| e6 | COLMAP incremental mapper | 62 min | 1279 / 1280 | **27.56** | **0.909** | **0.274** |
| e10 | telemetry + bootstrap + bundle adjustment | **22 min** | 1278 / 1280 | 24.72 | 0.867 | 0.390 |
| e11 | e10 + rig constraint | 22 min | 1278 / 1280 | 24.97 | 0.872 | 0.380 |

Other measurements:

- Bundle adjustment converges (mean reprojection error 0.68 px), and the starting poses from the telemetry
  agree with COLMAP's to 0.58 m (median) before refinement.
- Start-to-end distance of the reconstructed path (the drone landed where it took off): 0.13 m with COLMAP,
  1.9 m with telemetry poses. The telemetry height drift (see [telemetry](../drone360/telemetry.md#height-drift))
  is kept, because only neighbouring frames are matched and nothing ties the end of the flight to its start.
- The quality loss is uniform along the flight (2 to 3.4 dB in every fifth of it), so it is not caused by the
  start-to-end drift alone. The camera intrinsics agree to within 0.1 px. The crops of one frame are less
  consistent with each other than in the COLMAP model (relative rotation error p95 1.0 deg vs 0.45 deg), and a
  few frames are badly placed. The rig constraint removes these outliers but gains only 0.25 dB.

## Conclusion

The telemetry makes the pose step about 3x faster, but the model is clearly worse (-2.6 dB PSNR), so the
pipeline keeps COLMAP's mapper. The fixed crop orientation of the DJI Studio panorama is the useful finding:
for longer flights, the next things to try are using the telemetry only to choose which images to match
(spatial and loop-closure pairs) while COLMAP still estimates the poses, and a rig-aware bundle adjustment
(the 8 crops of a frame as one camera rig).
