# drone360: 360° drone video to a 3DGS model

One command takes a 360° drone video to a trained Gaussian Splatting model, a quality report and a
flight path checked against the drone's own telemetry.

- [Requirements](#requirements)
- [Install](#install)
- [Run](#run)
- [Steps in detail](#steps-in-detail)
- [Outputs](#outputs)
- [Moving to another computer](#moving-to-another-computer)
- [Fixes applied to third-party code](#fixes-applied-to-third-party-code)
- [Troubleshooting](#troubleshooting)

## Requirements

- Windows 10/11, 64-bit
- NVIDIA GPU with driver **570 or newer** (CUDA 12.8; needed for RTX 50-series)
- ~15 GB free disk, internet during setup only
- The repository in a short path without spaces or non-ASCII characters, e.g. `C:\drone360`

## Install

```bat
scripts\windows\setup.bat
```

Everything goes into the repository folder; nothing system-wide is changed (no PATH, registry or global packages):

| Component | Version | Source |
|---|---|---|
| Python (via portable micromamba) | 3.10 | conda-forge |
| PyTorch | 2.7.1 + CUDA 12.8 | download.pytorch.org |
| gsplat | 1.5.3, prebuilt Windows wheel | [gsplat-windows-builds](https://github.com/nagadomi/gsplat-windows-builds) |
| nerfstudio | 1.1.5 | PyPI |
| COLMAP | 3.9.1, CUDA build | github.com/colmap/colmap |
| FFmpeg | static build | gyan.dev |

The setup can be run again at any time: finished parts are skipped. Log: `logs\setup.log`.
It ends with the environment check (`scripts\windows\check.bat`), which tests the GPU, PyTorch, the gsplat CUDA
kernels, nerfstudio, COLMAP (GPU and CPU feature extraction) and FFmpeg.

## Run

The input is the **equirectangular (panoramic) video exported from DJI Studio**
([step by step](dji-studio-export.md)), plus the original `.OSV` file(s) for the telemetry:

```bat
scripts\windows\run.bat D:\flights\campus_pano_4k.mp4 campus --osv D:\flights\DJI_0023_D.OSV
```

A long flight is saved by the drone as several OSV files (a new file about every 4 GB, i.e. every 2.5–3 min).
Export them as one video and give all OSV files to `--osv` in the same order; the telemetry is joined on one
time line.

| Option | Default | Meaning |
|---|---|---|
| `--every S` | 1.8 | one 360° frame every S seconds of video |
| `--frames N` | – | a fixed number of frames instead of `--every` |
| `--crops 8\|14` | 8 | perspective views per 360° frame |
| `--match-frames N` | 4 | COLMAP matches each frame with the next N frames |
| `--iters N` | 30000 | training iterations |
| `--cache-images cpu\|gpu` | cpu | where training images are kept (gpu is faster, needs more memory) |
| `--live` | off | open the web viewer during training (http://localhost:7007, ~20% slower) |
| `--no-retry` | off | disable the automatic SfM retry |
| `--eval-split fraction\|leg\|gap\|custom` | fraction | `leg`: train on the first half of the flight, test on the second; `gap`: hold out the middle 20% of the flight (views the model never saw); `custom`: the 360 frames listed in `runs\<name>\state\split.json` (`{"test": [...], "drop": [...]}`, 0-based) are held out / left out; analyse either with `python -m drone360.offpath <run>` (PSNR by distance from the training cameras, up to 16+ m) |
| `--method splatfacto\|splatfacto-big` | splatfacto | nerfstudio configuration |
| `--ns-args "..."` | – | extra nerfstudio training options |
| `--downscale N` | 1 | train on images downscaled by N |
| `--from-step STEP` | – | re-run from a step (`frames`, `sfm`, `train`, `eval`, `export`, `telemetry`, `report`) |
| `--only STEP` | – | run one step |

A stopped run continues where it stopped when the same command is run again.

After a run:

```bat
scripts\windows\view.bat campus          :: interactive viewer, http://localhost:7007
scripts\windows\flythrough.bat campus    :: video along the flight path: runs\campus\flythrough.mp4
scripts\windows\flythrough.bat campus --pitch 30   :: the same, view tilted 30 deg down (flights high above the ground)
scripts\windows\web.bat campus           :: browser viewer: http://localhost:8080
```

`web.bat` writes `runs\campus\web\` (a compact `scene.splat`, the flight path and an `index.html`) and serves it.
The viewer opens **on the flight path** (where the model is sharp) instead of at the scene origin, which is
usually outside or inside geometry. It has first-person controls (WASD / Q / E, drag to look) and a
"Fly the path" mode, with a key guide in the corner (Shift faster, R back to start, Esc stop).
**Chase view** (button or `C`) follows the drone from a short distance behind and slightly above it, with
the drone shown as a marker; it works with "Fly the path" and the slider. The camera stays close to the path,
where the model is sharpest.
**Overview** (button or `O`) shows the whole scene from above: a second, lighter model is written as
`top.splat` with the ceiling cut away (cut height = the densest layer above the flight path) and far-away
floaters dropped; drag to rotate, wheel to zoom. The path and its START / END labels are drawn on top of the
model. `--no-overview` skips it. The folder can be put on any static web host. The browser file keeps the
view-dependent colour (spherical harmonics) up to degree 2, the most the browser library renders, in a compact
quantised format (`scene.d3sh`, about 1/5 of the `.ply`). Measured on the held-out images of the garage model:

| What the browser shows | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Full trained model (SH degree 3, for reference) | 27.56 | 0.909 | 0.274 |
| Base colour only (the earlier `.splat` export) | 24.03 | 0.885 | 0.316 |
| **Compact export, SH degree 2** (default) | **26.29** | **0.902** | **0.290** |

The export also drops Gaussians that are almost transparent or large and faint (about 3%; no change in PSNR).
`--sh-degree 0` writes the earlier, smaller base-colour file.

To share a model as **one file** (e.g. by e-mail), add `--standalone`:
`python -m drone360.web_export <run> --standalone --title "..."` writes `web\viewer_standalone.html` with the model
inside. It opens with a double-click in any modern browser (internet is needed once for the 3D library).

The viewer works in metres, taken from the telemetry step. For a flight without telemetry the scale is estimated
from the flight time and an assumed mean speed (`--assume-speed`, default 3 m/s); distances are then shown with "≈".

## Steps in detail

### 1. Frames
FFmpeg samples the panorama at a constant rate (`--every`, default one frame every 1.8 s).
The drone flies at a fairly constant speed, so a constant time step is close to a constant distance step.
On the garage flight, twice as many frames (`--every 0.9`) improved views away from the path by 1–2 dB
([report](../experiments/2026-11-offpath-quality.md)). Training time depends on the number of iterations, not on the
number of frames, so more frames mostly cost SfM time.

### 2. Camera poses (SfM)
nerfstudio splits each equirectangular frame into 8 perspective crops (960x960, 120° field of view:
4 on the horizon every 90°, 2 tilted up, 2 tilted down), which together cover the full sphere.
COLMAP then extracts SIFT features (on the GPU when available, otherwise on the CPU),
matches them **sequentially** (each crop against the crops of the next `--match-frames` frames)
and runs incremental mapping and bundle adjustment.

Two safeguards were added after the garage tests:
- COLMAP sometimes writes a tiny model as `sparse/0` and the real one as `sparse/1`; the largest model is
  always used.
- **Automatic retry:** if fewer than 90% of the images register, frames are extracted more densely
  (every 2/3 of `--every`) and SfM runs once more; the better result is kept. Below 50% the run stops
  before training.

### 3. Training
nerfstudio `splatfacto` (gsplat rasterizer), 30k iterations by default.
10% of the images are held out for evaluation.

### 4. Evaluation
`ns-eval` renders the held-out views and reports PSNR, SSIM and LPIPS, plus a figure with the best,
median and worst view.

### 5. Export
The model is exported as `splat.ply` (opens in [SuperSplat](https://superspl.at/editor) or any 3DGS viewer).

### 6. Telemetry
The `.OSV` file carries per-frame metadata (position, velocity, attitude, altitude) in a protobuf stream.
It is decoded, synchronised with the frames, and the COLMAP camera path is aligned to it with a similarity
transform (Umeyama). The RMS difference checks the poses; the scale factor gives the model metres.
See [telemetry.md](telemetry.md).

### 7. Report
`report.md` / `report.json`: hardware, software versions, time per step, registration rate, metrics,
telemetry check.

## Outputs

`runs\<name>\`:

| File | Content |
|---|---|
| `report.md`, `report.json` | summary of the run |
| `export\splat.ply` | the model |
| `figures\eval_comparison.jpg` | real vs rendered held-out views |
| `figures\telemetry.png`, `figures\colmap_vs_telemetry.png` | flight path and validation |
| `telemetry\frame_metadata.csv` | per-frame telemetry |
| `flythrough.mp4` | after `flythrough.bat` |
| `logs\` | full output of every step |

## Moving to another computer

```bat
scripts\windows\pack.bat E:\drone360
```

copies the installed folder without results, caches and git data. On the target computer run
`scripts\windows\check.bat`; no internet is needed, only an NVIDIA driver >= 570.

## Fixes applied to third-party code

The setup script applies two small fixes to the installed packages (inside `env\` only) and the
environment check verifies them. Both are marked with the comment `drone360 patch`.

| Package | Problem | Effect | Fix |
|---|---|---|---|
| gsplat 1.5.3, `strategy/default.py` | `if step % self.reset_every == 0 & step > 0:` — `&` binds tighter than `>`, so the condition is always false | the periodic opacity reset never runs: ~2x more Gaussians, slower training, ~2 dB lower PSNR | `&` → `and` |
| nerfstudio 1.1.5, `process_data/colmap_utils.py` | the sequential matcher always uses COLMAP's default overlap of 10 images | with 8 crops per frame each crop links only to the next frame, so one weak link splits the model | pass `--SequentialMatching.overlap` from the pipeline (`DRONE360_SEQ_OVERLAP`) |

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `NVIDIA driver ... < 570` | update the NVIDIA driver (needs admin rights) |
| `GPU arch sm_XX not supported by this torch build` | the GPU is newer than CUDA 12.8 supports |
| `gsplat opacity-reset fix is missing` | run `setup.bat` again |
| COLMAP GPU check fails, everything else OK | fine: CPU SIFT is used automatically (slower) |
| `registered only N/M images` | COLMAP could not connect the frames (blur, fast turns, little overlap); try `--every 1.2` |
| `path has non-English characters` | move the folder to e.g. `C:\drone360` |
| training stops at once with `CUDA error: out of memory` in `pin_memory` | too many images for the computer's memory (a long flight, ~5,000 crops): train on part of the frames (list every second 360 frame as `"drop"` in `runs\<name>\state\split.json`, then the same command with `--eval-split custom --from-step train`) or use `--downscale 2` |
| a step failed | read `runs\<name>\logs\<step>.log`, fix, run the same command again |
