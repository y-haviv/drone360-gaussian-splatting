# drone360: 3D mapping from 360° drone video with Gaussian Splatting

A pipeline that turns a 360° drone video into a 3D model you can move through, using
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (3DGS), and checks the
reconstructed flight path against the drone's own telemetry.

Built on open-source tools: [nerfstudio](https://github.com/nerfstudio-project/nerfstudio) (splatfacto),
[gsplat](https://github.com/nerfstudio-project/gsplat), [COLMAP](https://github.com/colmap/colmap) and
[FFmpeg](https://ffmpeg.org/).

<p align="center">
  <img src="docs/images/drone360_flythrough.gif" width="420" alt="Fly-through rendered from a 3DGS model of an underground parking garage">
  <br><em>Rendered from a trained model along the drone's flight path (dataset: underground parking garage).</em>
</p>

## Method

```mermaid
flowchart LR
    V[360° video] --> F[Frames<br/>ffmpeg]
    F --> P[8 perspective crops<br/>per frame]
    P --> S[Camera poses<br/>COLMAP]
    S --> T[3DGS training<br/>splatfacto / gsplat]
    T --> E[Evaluation<br/>PSNR / SSIM / LPIPS]
    T --> X[Export<br/>.ply, viewer, fly-through]
    O[Drone telemetry] --> G[Path validation<br/>and metric scale]
    S --> G
```

1. **Frames.** Frames are sampled from the video at a fixed interval, so that neighbouring frames overlap.
2. **Camera poses.** Each 360° frame is split into 8 ordinary perspective views (COLMAP needs a pinhole-type
   camera), and COLMAP finds where the camera was for every view (Structure from Motion).
3. **Training.** splatfacto fits hundreds of thousands of 3D Gaussians to the images.
4. **Evaluation.** Images held out of training are rendered from the model and compared with the real ones:
   PSNR and SSIM (higher is better) and LPIPS (lower is better).
5. **Telemetry.** The flight path recorded by the drone is compared with the COLMAP path, which checks the
   camera poses and gives the model a scale in metres.

Details: [docs/drone360/pipeline.md](docs/drone360/pipeline.md).

## Datasets and experiments

| Date | Dataset | Capture | Main result | Report |
|---|---|---|---|---|
| 11/2026 | Underground parking garage | DJI Avata 360, 142 s, one out-and-back pass | PSNR 28.1 dB on held-out views; path within 0.44 m of telemetry | [garage](docs/experiments/2026-11-garage-360.md) |
| 11/2026 | Same garage: quality away from the path | train on the first half, test on the second | ~19 dB at 1–4 m from the path; denser frames +1–2 dB | [off-path quality](docs/experiments/2026-11-offpath-quality.md) |
| 11/2026 | Same garage: poses from telemetry | telemetry + short COLMAP bootstrap instead of the full mapper | pose step 3x faster, but -2.6 dB PSNR; not adopted | [telemetry SfM](docs/experiments/2026-11-telemetry-sfm.md) |
| 11/2026 | Same garage: global SfM (GLOMAP) | COLMAP 4 global mapper, crops as one camera rig | pose step 8x faster, but -3.5 dB PSNR; not adopted | [global SfM](docs/experiments/2026-11-global-sfm.md) |
| 11/2026 | Same garage: floaters off the path | exposure compensation; pruning Gaussians few views rely on | 7.7% fewer Gaussians at equal PSNR; floaters remain (capture limit) | [floaters](docs/experiments/2026-11-floaters.md) |
| 11/2026 | Outdoor flights from another pilot (public samples) | DJI Avata 360, 3 clips: lines at ~54 m and ~107 m, a vertical climb; GPS | all run unchanged, every image registered; 32-36 dB PSNR, path 0.1-0.25 m from GPS on the best runs; revealed and fixed viewer bugs | [outdoor samples](docs/experiments/2026-11-outdoor-sample.md) |
| 12/2026 | Second set of public sample flights | DJI Avata 360: a full orbit, an indoor flight with several passes, a 78 m climb over a pond, a forest without GPS, a lake | 4 of 5 run unchanged (orbit path 0.10 m from GPS, pond height within 5 cm, forest without GPS); the lake fails cleanly (moving water); close foliage needs very dense frames (forest 19.9 -> 24.1 dB with 3x the frames) | [second sample set](docs/experiments/2026-12-second-sample-set.md) |
| 12/2026 | Filling a gap in the flight | hold out the middle 20% of the flight, test there; 4 flights | high straight lines lose 1.6-2.6 dB 16+ m from the path, the orbit 7.7 dB, the indoor flight 8.7 dB: the closer the scene, the faster quality drops; an orbit is not better than a line | [gap test](docs/experiments/2026-12-gap-test.md) |
| 12/2026 | Newer COLMAP mapper and GPS priors | COLMAP 3.11.1 mapper, with and without the drone's positions as priors, on the same matches | +2.4 dB on one flight, fails on another, equal on the garage (only with the priors); COLMAP 3.9.1 kept | [COLMAP version and GPS priors](docs/experiments/2026-12-colmap-version-gps-priors.md) |
| 12/2026 | Accuracy against laser ground truth; value of extra passes | public handheld 360 dataset with LiDAR poses (Holo360D): a hall, a corridor, streets; same held-out loop trained with 0/1/2 nearby passes | camera path within 7 cm of the ground truth with dense frames (20-30 cm median where registration struggles); a parallel pass 1.4 m away +1.8 dB, the spot itself +5 dB | [ground truth and extra passes](docs/experiments/2026-12-ground-truth-holo360d.md) |
| 12/2026 | Masks for what moves with the camera | Holo360D operator masks: greyed before COLMAP, ignored in training | hall: camera path 0.53 -> 0.04 m RMS, every frame placed; streets: more accurate but fewer frames placed | [masks](docs/experiments/2026-12-masks.md) |
| 12/2026 | Flying inside the model | collision map from the model; Depth Anything V2 on rendered views; a simulated drone steering by it | walls closed on 99% of straight flights; the depth network alone avoids obstacles on 38 of 40 random flights (blind: 4 of 40) but cannot yet navigate the whole aisle (scale jumps between views) | [flying inside the model](docs/experiments/2026-12-flying-inside-the-model.md) |
| 12/2026 | Autonomous flight in public models with collision geometry | three walkable SuperSplat scenes (CC BY 4.0); Depth Anything flies a virtual drone, the scenes' voxels judge | with the scale of every image from a few known points: every route completed (41/41, 77/77, 105/105 waypoints), at most 1/40 random flights with a collision; with one fixed scale 27/41, 49/77, 78/105 | [public model flight](docs/experiments/2026-12-public-model-flight.md) |
| 12/2026 | Indoor flight through a building; a route planned on the map | DJI Avata 360, 6 min 46 s, 238 m of corridors on two floors, no GPS | 96% of the images registered, PSNR 24.1 dB, path 0.66 m from telemetry; a planned route visits the four farthest places and returns in 131 m, closer than 0.3 m to a wall on 1.7% of it (the flight: 10%) | [building flight and route](docs/experiments/2026-12-building-flight-route.md) |

Each new dataset gets its own report in [`docs/experiments/`](docs/experiments) and a row here.

### Example: underground parking garage

| Real image vs model render (held-out views) | Flight path: COLMAP vs telemetry |
|---|---|
| <img src="docs/images/drone360_eval_comparison.jpg" width="380"> | <img src="docs/images/drone360_colmap_vs_telemetry.png" width="380"> |

### Example: outdoor flights by another pilot

| 54 m line | 107 m line | vertical climb |
|---|---|---|
| <img src="docs/images/drone360_outdoor_0002_flythrough.gif" width="260"> | <img src="docs/images/drone360_outdoor_0001_flythrough.gif" width="260"> | <img src="docs/images/drone360_outdoor_0003_flythrough.gif" width="260"> |

Rendered from the trained models; public DJI Avata 360 sample footage, run without changes
([details](docs/experiments/2026-11-outdoor-sample.md)).

### Example: second set of sample flights

| orbit | indoor, several passes | climb over a pond | forest (no GPS) |
|---|---|---|---|
| <img src="docs/images/drone360_sample2_orbit.gif" width="200"> | <img src="docs/images/drone360_sample2_indoor.gif" width="200"> | <img src="docs/images/drone360_sample2_pond_climb.gif" width="200"> | <img src="docs/images/drone360_sample2_forest.gif" width="200"> |

Rendered from the trained models; public DJI Avata 360 sample footage, run without changes
([details](docs/experiments/2026-12-second-sample-set.md)).

## Main findings so far

- **The pipeline works on other flights.** Three outdoor flights by another pilot (a 54 m line, a 107 m line, a
  vertical climb) ran without any change; every image was registered and the camera path agrees with GPS to
  0.1-0.25 m on the best runs. They also revealed two viewer bugs that the garage hid (now fixed).
  ([details](docs/experiments/2026-11-outdoor-sample.md))
- **How fast quality drops away from the path depends on how close the scene is, not on the flight shape.**
  Hiding the middle of the flight costs high straight lines 1.6-2.6 dB even 16+ m away, but the orbit 7.7 dB and
  the indoor flight 8.7 dB (even 0.5 m from another pass). Close scenes (a garage, a room) need dense passes at
  several heights and headings. ([details](docs/experiments/2026-12-gap-test.md))
- **The camera path is accurate to centimetres, and extra passes pay off measurably.** Against laser-scanned
  ground truth the COLMAP path is within 7 cm (dense frames, corridor) to 20-30 cm (median, harder scenes). On the
  same held-out loop, a parallel pass 1.4 m away adds +1.8 dB and covering the spot itself +5 dB - but only where
  the poses are right. ([details](docs/experiments/2026-12-ground-truth-holo360d.md))
- **Hiding what moves with the camera makes the path far more accurate.** Masking the operator of a handheld
  360 rig took the camera path on a hall from 0.53 m to 0.04 m RMS against LiDAR and placed every frame.
  ([details](docs/experiments/2026-12-masks.md))
- **A depth network can fly inside the blurred model.** Seeing only pictures rendered from the model, Depth
  Anything V2 avoids obstacles on 38 of 40 random flights (a drone that does not look: 4 of 40); navigating the
  whole aisle on its own still fails, because its scale jumps between views.
  ([details](docs/experiments/2026-12-flying-inside-the-model.md))
- **With its scale fixed, the depth network can navigate.** In three sharp public models with their own collision
  geometry, scaling every image from a few points of known distance (as visual-inertial odometry gives a real
  drone) took the virtual drone through every waypoint of six routes in each, with a collision on at most 1 of 40
  random flights; with one fixed scale it reached only 27 of 41, 49 of 77 and 78 of 105 waypoints. A simple image
  tracker did not measure the scale well enough; a full visual-inertial odometry is the next step.
  ([details](docs/experiments/2026-12-public-model-flight.md))
- **A drone can plan its route on the map.** On a 6-minute indoor flight through a building (96% of the images
  registered, no GPS), A* on the model's collision map plans a mission to the four farthest places of the flight
  and back in 131 m instead of the 238 m flown, and keeps farther from the walls than the flight did.
  ([details](docs/experiments/2026-12-building-flight-route.md))
- **A newer COLMAP is not better everywhere.** On the same matches the 3.11.1 mapper gains 2.4 dB on one flight,
  fails on another and bends the garage path unless the drone's GPS positions are added as priors; 3.9.1 stays.
  ([details](docs/experiments/2026-12-colmap-version-gps-priors.md))
- **Limits found:** moving content (cars, clouds, water) blurs; a flight low over open water cannot be
  reconstructed; a short, low flight through dense foliage needs very dense frames (one every 0.2 s: 19.9 ->
  24.1 dB).
  ([details](docs/experiments/2026-12-second-sample-set.md))
- **Quality drops away from the flight path.** Held-out views on the path reach ~28 dB; new views 1–4 m to the
  side ~19 dB. Changing training settings does not fix this; more frames help a little. The limit is the
  capture: one pass along one line gives few viewpoints. ([details](docs/experiments/2026-11-offpath-quality.md))
- **More frames help only up to a point.** 160 frames (one every ~0.9 s) instead of 80 improves the model;
  360 frames give the same quality as 160 at about 5x the processing time.
  ([details](docs/experiments/2026-11-offpath-quality.md#follow-up-even-more-frames-360-instead-of-160))
- **The browser viewer now shows view-dependent colour.** Keeping the spherical harmonics (degree 2) in a
  compact export raises held-out PSNR in the browser from 24.0 to 26.3 dB (full model: 27.6).
  ([details](docs/drone360/pipeline.md))
- **The drone's indoor height estimate drifts.** It ends 1.4 m below take-off although the drone landed where it
  took off; the COLMAP path closes to within a few cm, and the horizontal paths agree to ~0.25 m.
  ([details](docs/drone360/telemetry.md#height-drift))

## Running it

```bat
scripts\windows\setup.bat          :: install (once)
scripts\windows\check.bat          :: check the installation
scripts\windows\run.bat flight_pano.mp4 my_run --osv DJI_0001_D.OSV
scripts\windows\web.bat my_run     :: browser viewer: walk through the model (WASD + mouse)
scripts\windows\route.bat my_run   :: after web.bat: plan a route on the model's collision map
scripts\windows\track.bat DJI_0001_D.OSV   :: fast: the flight path and the 360 view at every point, no model
```

The input is the 360° panorama exported from DJI Studio ([how](docs/drone360/dji-studio-export.md)),
plus the drone's `.OSV` file(s) for the telemetry. Options, outputs and troubleshooting:
[docs/drone360/pipeline.md](docs/drone360/pipeline.md).

**Requirements:** Windows 10/11 and an NVIDIA GPU with driver 570 or newer (CUDA 12.8).
`setup.bat` installs Python, PyTorch, nerfstudio, gsplat, COLMAP and FFmpeg into the repository folder
(about 10 GB, git-ignored).
**Tested on:** Windows 11, RTX 4050 Laptop GPU (6 GB).

## Tests

Unit tests cover the parts that run without a GPU: telemetry decoding and alignment, held-out split, quality
versus distance, the browser export, masks, the collision map, route planning, the flight track and the
SuperSplat collision reader.

```bat
pip install numpy pillow pytest
pytest -q
```

## Documentation

| | |
|---|---|
| [Pipeline and usage](docs/drone360/pipeline.md) | steps, options, outputs, viewers, troubleshooting |
| [Exporting from DJI Studio](docs/drone360/dji-studio-export.md) | preparing the input video |
| [Telemetry](docs/drone360/telemetry.md) | reading the drone's data and validating the camera path |
| [Fast flight track](docs/drone360/track.md) | the flight path and the 360 view at every point in under a minute, without a 3D model |
| [Experiments](docs/experiments) | one report per dataset / experiment |
| [Roadmap](docs/roadmap.md) | what comes next |

## Repository layout

```
├── src/drone360/         pipeline code: frames, SfM, training, evaluation, telemetry, viewers
├── scripts/
│   ├── windows/          setup / check / run / view / web / flythrough / pack / route / track
│   ├── depth_flight/     depth network and simulated drone, in our model and in a public model
│   └── compare_runs.py   table comparing finished runs
├── requirements/         pinned dependencies
├── tests/                unit tests (CPU only)
└── docs/                 method, experiments, figures
```

## Limitations

- Views far from the flight path are blurry, more so the closer the scene (see findings above and the
  [roadmap](docs/roadmap.md)).
- Moving content (cars, clouds, water, people) is blurred or dropped; the method assumes a static scene.
- Windows only for now.

## Acknowledgements

This work builds on nerfstudio, gsplat, COLMAP and FFmpeg; see their licenses.
The setup script applies two small fixes to installed third-party code, documented in
[docs/drone360/pipeline.md](docs/drone360/pipeline.md#fixes-applied-to-third-party-code).

## License

[MIT](LICENSE)
