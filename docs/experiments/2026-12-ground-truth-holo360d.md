# Experiment: accuracy against laser ground truth, and the value of extra passes (December 2026)

## Why

Until now the camera path was checked only against the drone's own telemetry, which itself drifts (indoors by
over a metre in height). And the capture rule from the [gap test](2026-12-gap-test.md) ("close scenes need
several passes") was an inference, not a measurement. A public dataset with laser-scanned ground truth answers
both questions.

## Data

[Holo360D](https://huggingface.co/datasets/ouou123/Holo360D) (ECCV 2026): 360° panoramas (2880x1440, about one per
second) from a 360 camera mounted on a handheld laser scanner, with ground-truth camera poses from the LiDAR.
Only the panoramas and the poses were downloaded (HTTP range requests on the published zips, 0.04-1.3 GB per
scene instead of 7-60 GB). No image of the dataset is shown here: the person carrying the rig and passers-by are
in every frame.

| Scene | Space | Walk | Used |
|---|---|---|---|
| `Indoor_001` | a hall, 18 x 18 m | 130 m in 6 min: in, an outer and an inner loop ~1.5 m apart, back out | every panorama (338, ~0.5 m apart) |
| `Indoor_012` | a corridor and lobby, 16 x 35 m | 138 m in 9 min, mostly one pass | every panorama (480, ~0.3 m apart) |
| `Outdoor_010` | streets, 130 x 95 m | 324 m in 20 min, partly looping | every 3rd panorama (343, ~1.3 m apart) |

The panoramas go through the unchanged pipeline from the SfM step on (`--from-step sfm --no-retry`, 8 crops per
panorama). The COLMAP camera centres are aligned to the ground truth with a similarity transform (Umeyama), as in
the telemetry comparison.

## Result 1: how accurate is the camera path?

| Scene | Registered | RMS | Median | Max | RMS / path length |
|---|---|---|---|---|---|
| hall, one panorama per ~1 m | 19% (split into 3 models) | - | - | - | - |
| hall, one panorama per ~0.5 m | 56% of crops, 282 of 338 panoramas | 0.53 m | **0.21 m** | 2.5 m | 0.41% |
| corridor, one panorama per ~0.3 m | **98% of crops, all 480 panoramas** | **0.08 m** | **0.07 m** | 0.33 m | 0.06% |
| streets, one panorama per ~1.3 m | 66% of crops, 234 of 343 panoramas | 0.41 m | **0.30 m** | 0.97 m | 0.13% |

<img src="../images/drone360_holo_indoor_colmap_vs_ground_truth.png" width="300"> <img src="../images/drone360_holo_corridor_colmap_vs_ground_truth.png" width="300"> <img src="../images/drone360_holo_outdoor_colmap_vs_ground_truth.png" width="300">

Hall, corridor, streets.

- With a 360 camera alone and dense frames, the path is within **7 cm** of the laser ground truth (corridor, every
  panorama registered); where registration struggles (hall, streets) the median error is 20-30 cm.
- Indoors the spacing decides whether it works at all: 1 m between panoramas fails (19%), 0.5 m registers 56%,
  0.3 m (corridor) 98%.
- The large errors sit in one place: the end of the inner loop, just before COLMAP loses the walk. The path
  **bends before it breaks** - the same failure the telemetry exposed on the garage without GPS priors.

## Result 2: what is a second pass worth?

The hall walk has two parallel loops about 1.5 m apart. The same held-out loop (every second panorama of the
inner loop, 154 crops) is evaluated in three trainings, with the new `--eval-split custom` (frames listed in
`state/split.json`):

| Training | Nearest training camera to the test views (median) | PSNR all views | PSNR well-mapped part, level/up views |
|---|---|---|---|
| A: neither loop | 2.9 m | 15.95 | 17.56 |
| B: + the parallel loop | 1.4 m | 16.94 | **19.34 (+1.8)** |
| C: + the other half of the inner loop | 0.5 m | 19.39 | **22.51 (+5.0)** |

<img src="../images/drone360_holo_passes_psnr.png" width="560">

- A parallel pass 1.4 m away improves the views in between by **+1.8 dB**; covering the spot itself by +5 dB.
  This turns the capture rule into a measurement: in close scenes every extra pass nearby pays.
- Where COLMAP's poses drifted (the end of the inner loop) the parallel pass adds **nothing** (14.43 -> 14.47 dB):
  extra passes only help if the poses are right.
- Absolute PSNR is low because the person carrying the rig fills the downward views (those crops score
  1.2-1.6 dB below the level views in every training) and passers-by appear in the test images; the comparison between A, B and C is
  unaffected because all three are scored on the same views.

## Limits

- Handheld, not a drone; the operator is in every frame and is not masked.
- Three scenes. Training the corridor model at full resolution ran out of GPU memory (3,776 crops); its
  accuracy result does not depend on training.
