# Experiment: quality away from the flight path (November 2026)

## Question

The garage model scores PSNR 28 on held-out images along the flight path, yet looks blurry when the viewer
moves sideways or turns. How fast does quality drop away from the path, and which changes help?

## Method: the "leg" split

The garage flight is out-and-back. With `--eval-split leg` the model is trained on the **first half** of the
flight only and tested on **every image of the second half**: positions and viewing directions it never saw.
`python -m drone360.offpath <run>` then pairs each test image with the distance from its camera to the nearest
training camera (in metres, from the telemetry scale) and reports PSNR per distance band.

Same data for every run: 80 frames x 8 crops from the 4K panorama, the same COLMAP poses (reused), 301 training
and 319 test images, splatfacto 30k iterations, laptop RTX 4050 (6 GB). Run e2 uses 160 frames instead
(1 280 crops, 99.9% registered; 639 training and 640 test images, so its view counts differ).

## Results

PSNR [dB] of held-out views by distance to the nearest training camera (number of views in brackets):

| Run | Change | Mean | ≤ 0.5 m (80) | 0.5–1 m (24) | 1–2 m (67) | 2–4 m (60) | > 4 m (88) | SSIM | LPIPS |
|---|---|---|---|---|---|---|---|---|---|
| e0 | baseline | 17.12 | 21.32 | 19.56 | 19.50 | 18.81 | 9.67 | 0.710 | 0.486 |
| e3 | bilateral grid + pose refinement (SO3xR3) + anti-aliasing | 17.10 | 21.79 | 19.21 | 19.35 | 18.95 | 9.30 | 0.701 | 0.489 |
| e4 | splatfacto-big | 17.38 | 20.97 | 18.98 | 18.89 | 18.41 | 11.84 | 0.706 | 0.474 |
| e5 | scale regularisation | 17.01 | 21.27 | 19.30 | 19.28 | 18.83 | 9.53 | 0.708 | 0.490 |
| **e2** | **twice as many frames (160, one every 0.9 s)** | **17.94** | **21.91** (183) | **21.58** (89) | **20.47** (151) | 18.91 (49) | 9.14 (168) | **0.745** | **0.448** |
| e1 | 8K panorama → 1920 px crops | – | – | – | – | – | – | – | – |

For comparison, the usual split (every 10th image along the whole path) gives **28.1 dB** for the same
configuration.

- **e1** was stopped at step 2 900: the model had grown to 1.6 M Gaussians and training slowed to a halt.

## Findings

1. **The drop is real and measurable.** From 28 dB on the path to about 21 dB for new views within 0.5 m and
   about 19 dB at 1–4 m. Regions the first half of the flight never reached (> 4 m) are not reconstructed at all
   (≈ 10 dB). This is exactly the blur seen in the viewer.
2. **More frames help.** Doubling the frames (e2) is the only change that clearly improves new views:
   +2.0 dB at 0.5–1 m, +1.0 dB at 1–2 m, SSIM 0.71 → 0.75, LPIPS 0.49 → 0.45. COLMAP also registers 99.9%
   instead of 97%. The cost is SfM time (66 min instead of 20) and more training images.
3. **Training settings do not fix it.** Exposure compensation, pose refinement, anti-aliasing, a larger model
   and scale regularisation all stay within ±0.5 dB of the baseline at 0–4 m. The larger model only helps in the
   unseen regions (> 4 m), where nothing is usable anyway, and costs 2.6x the training time.
4. **So the limit is the input, not the optimiser.** One pass along one line gives few views of each surface
   from different positions. Improvements have to add information: more viewpoints (capture), higher image
   resolution, or geometric priors (depth/normal supervision).

## Follow-up: even more frames (360 instead of 160)

Since 2x frames helped, the next question was whether to go further. These runs use the full flight with the
standard split (every 10th image held out), so they measure quality on the path, not off it.

| Run | Frames | Iterations | PSNR | SSIM | LPIPS | Gaussians | SfM | Training |
|---|---|---|---|---|---|---|---|---|
| e6 | 160 | 30 000 | 27.56 | 0.909 | 0.274 | 297 k | 66 min | 40 min |
| e7 | 360 | 30 000 | 27.13 | 0.902 | 0.310 | 125 k | 6.0 h | 66 min |
| e8 | 360 | 67 500 (densify until 33 750) | 27.60 | 0.907 | 0.288 | 126 k | (from e7) | 4.2 h |

e7 sees each image about half as often as e6, so e8 scales the iterations and the densification window by
the same factor (2.25x) for a fair comparison. COLMAP registered all 2 880 crops.

**Result: no gain.** With a fair training budget, 360 frames reach the same quality as 160 (PSNR +0.04 dB,
SSIM and LPIPS slightly worse) at about 5x the total time. Between 80 and 160 frames the extra views added
information; beyond that, consecutive frames are only ~0.4 s apart and mostly repeat it. 160 frames
(one every ~0.9 s) stays the setting used for the viewer.

## Next steps

| Step | Why |
|---|---|
| Use denser frames (`--every 0.9`) as the default | e2: the one change that helped; going further (360 frames) gave no gain |
| Depth/normal priors from a monocular depth network | constrains geometry where views are few |
| Flight pattern with lateral offsets / several heights | the most direct fix: real new viewpoints |
| Keep the leg split + `offpath` as the standard test | every change is judged on what free navigation needs |
