# Experiment: floaters when walking off the flight path (November 2026)

## What is seen

In the browser viewer the model is clean from the positions where the drone filmed. A few metres away from
them (walking with the keys), dark needle-like shapes, coloured blobs and pale columns appear in the air
near the path. The source crops are clean: DJI Studio removes the drone from the panorama.

## Cause

Gaussian Splatting fits every training image as well as it can. Anything that only one image shows (a small
change of exposure, motion blur, a person walking by, a small pose error) can be fitted with Gaussians placed
right in front of that camera: from the other cameras they are small, at a grazing angle or outside the view.
With one pass along one line, the space close to the path is seen only by the cameras next to it, so nothing
prevents this. These Gaussians are hidden from the training positions and appear when the viewer moves away
from them.

## What was tried

| Run | Change | Gaussians | Held-out PSNR | Weak Gaussians (supported by <= 2 views) |
|---|---|---|---|---|
| e6 | reference | 299 k | 27.56 | 22 972 |
| e6 + pruning | remove Gaussians supported by <= 2 training views (`drone360.prune`) | 276 k | 27.54 | 0 |
| e17 | per-image exposure / colour compensation during training (bilateral grid) | 252 k | 25.00 * | 13 189 |
| e17 + pruning | both | 239 k | 24.99 * | 0 |

\* With exposure compensation the held-out images are rendered without their own correction, so this PSNR is
not comparable with e6.

`drone360.prune` renders every training view once and measures, for each Gaussian, its blending weight in
that view; a view supports the Gaussian when the weight is at least 10% of its largest weight and at least
half a pixel.

Visual check: the three versions (e6, e6 + pruning, e17 + pruning) were compared in the browser at the
place where the floaters were noticed, walking off the path. No clear difference was seen.

## Conclusion

- Exposure compensation halves the number of weak Gaussians, so exposure changes between frames are one
  source of them, and pruning removes 7.7% of the model at no cost in PSNR.
- Neither removes the visible floaters. They come from the lack of viewpoints away from the single flight
  line, the same limit measured in the [off-path experiment](2026-11-offpath-quality.md) (28 dB on the path,
  about 19 dB at 1-4 m from it). The example viewer for the same flight shows them too; its camera follows
  behind and above the path, which hides them.
- The fix is in the capture: several passes through the same area at different heights or on parallel
  lines, so that every region is seen from several positions.
