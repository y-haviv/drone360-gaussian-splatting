# Exporting the 360° panorama from DJI Studio

The DJI Avata 360 records each clip as an `.OSV` file with two unstitched fisheye images.
The pipeline needs one **equirectangular** (panoramic) video, which DJI Studio (free, from DJI) produces.
Stitching inside the pipeline was tested with the open-source OpenOSV tool and dropped: it registered
fewer images and gave a lower PSNR (see [the garage experiment](../experiments/2026-11-garage-360.md#stitching-dji-studio-vs-openosv)).

## Files from the drone

| File | Content | Needed |
|---|---|---|
| `DJI_<date><time>_<NNNN>_D.OSV` | full-quality 360° video (~3.3 GB per 2.5 min) | **yes** (export + telemetry) |
| `DJI_..._D.LRF` | low-resolution proxy | no |
| `.SRT`, others | | no |

The file name holds the recording date, time and a clip number. A flight longer than ~2.5–3 min is split
into several OSV files with consecutive numbers (e.g. `_0023_`, `_0024_`); all of them are needed, in order.
Copy them to a short path without spaces, e.g. `C:\flights\campus`.

## Export

1. Open DJI Studio → **Create Project** → **+ Import** → select the OSV file(s). Do not import `.LRF` files.
2. Drag the clip(s) onto the timeline, in clip-number order, with no gap. The timeline length must equal
   the flight length. Do not edit (no cuts, filters or transitions).
3. **Export**, with these settings:

| Setting | Value | Why |
|---|---|---|
| Export as | **Panoramic Video** | the full 360° frame |
| Export Range | Full Timeline | the whole flight |
| Export Method | Single Clip | one file even for several clips |
| Export Preset | Custom | |
| Resolution | **4K – 3840x1920** | the setting used in the experiments; 6K/8K files are much larger |
| Frame Rate | 30 fps | |
| Bitrate | High | better features for SfM |
| Noise Reduction | On, Speed Priority | as in the garage test |
| 10-Bit Color | Off | |

4. Check the result: a 2:1 panorama video (it looks stretched in a normal player; that is expected) with the
   same length as the flight. The garage clip (2:22 min) took ~3 min to export and was ~1.5 GB.

## Run

```bat
scripts\windows\run.bat C:\flights\campus\campus_pano_4k.mp4 campus --osv C:\flights\campus\DJI_..._0023_D.OSV
:: two clips, same order as on the timeline:
scripts\windows\run.bat C:\flights\campus\campus_pano_4k.mp4 campus --osv C:\flights\campus\DJI_..._0023_D.OSV C:\flights\campus\DJI_..._0024_D.OSV
```

## Common problems

| Problem | Fix |
|---|---|
| "Media Not Found" | the files were moved after the project was created: create a new project and import again |
| no "Panoramic Video" option | the imported file is not an OSV (e.g. LRF or MP4) |
| very slow export | close other programs; do not choose 6K/8K |
