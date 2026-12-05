# Fast flight track (no 3D model)

`drone360.track` shows where the drone flew and what it saw, in under a minute for a typical flight and without
building a 3D model. It is the quick look before (or instead of) the full pipeline, much like DJI Studio's
flight view.

<img src="../images/drone360_track_viewer.jpg" width="760">

Left: the 3D flight path, coloured by height, with the drone's position and heading. Right: the 360 picture taken
at that moment, which can be dragged around. Below: the height profile and a timeline (play, jump, 1-8x speed).

## Running it

```bat
scripts\windows\track.bat DJI_20261115154248_0023_D.OSV --close-height
scripts\windows\track.bat part1.OSV part2.OSV          :: a flight recorded as several files
```

or `python -m drone360.track <flight.OSV> [more parts] [options]`.

| Option | Default | |
|---|---|---|
| `--fps` | 1 | 360 pictures per second of flight |
| `--width` | 1280 | picture width (the proxy file is 1920 wide) |
| `--close-height` | off | remove the indoor height drift when the flight ends where it started (below) |
| `--pano FILE` | | take the pictures from an equirectangular export (e.g. DJI Studio) instead |
| `--name`, `--out` | file name, `runs/<name>/track` | |
| `--no-standalone` | | skip the single-file viewer |

Output in `runs/<name>/track/`:

| File | |
|---|---|
| `track_standalone.html` | the viewer with the pictures inside: one file, opened by double-click (the browser needs internet once, for the 3D library) |
| `index.html`, `track.json`, `pano/` | the same viewer as a folder, the path and per-picture data, the pictures |
| `telemetry.csv` | every telemetry record (one per video frame) |
| `flight.gpx`, `flight.kml` | the GPS track, for maps and Google Earth (outdoor flights only) |

## How it works

Only DJI's own files are used, all from the same folder as the `.OSV`:

- **Path:** the "CAM meta" track inside the video holds one record per video frame with the position, height,
  velocity and attitude ([telemetry](telemetry.md)). It is read from the small `.LRF` proxy when there is one
  (same records, 5 s for a 2.5-minute flight). Every picture gets the record of its own video frame, so there is
  no time offset between a picture and its position.
- **360 pictures:** the `.LRF` proxy is a 1920x960 video with the two fisheye images side by side (the lenses look
  up and down). Selected frames are stitched to equirectangular pictures with FFmpeg's `v360` filter. The lens
  field of view for the stitch is chosen per flight: the value (188-202 deg) with the least visible seam at the
  horizon on three frames (194 deg on all flights so far). Without a proxy, the two 3840x3840 streams of the
  `.OSV` are used (sharper, about 3x slower).
- **Orientation:** the centre of each picture is the drone's forward direction, and the picture turns with the
  drone's heading. Checked on the garage flight: in straight flight the optical flow expands from the centre
  column, and a turn of -110 deg moves the picture content by +110 deg. The viewer can keep the view's compass
  direction instead ("View keeps compass direction").
- **GPS and height:** the `.SRT` subtitle file gives latitude / longitude (zero without a fix, e.g. indoors) and
  the drone's height above take-off. It has its own rate (50 Hz next to 25 fps video), so its records are placed
  by time. Heights are shown above the take-off point when the `.SRT` is there.
- **North:** the telemetry's local frame is not aligned with north. When GPS is available, the path and the
  headings are turned so that the map's north is true north (best rotation between the two tracks).

## Accuracy

| Flight | Length | Local frame vs north | Path vs GPS after the rotation (RMS / max) |
|---|---|---|---|
| Public sample, line at 107 m | 194 m, 50 s | -16.45 deg | 0.13 m / 0.24 m |
| Public sample, line at 54 m | 173 m, 41 s | -16.57 deg | 0.20 m / 0.40 m |
| Public sample, vertical climb | 175 m, 46 s | -16.45 deg | 0.44 m / 0.85 m |

The rotation is the same on the three flights of one session; after it, the drone's heading matches the
direction of motion measured by GPS to within 1 deg.

**Indoor height drift.** In the garage the telemetry height ends 1.38 m below the start although the drone landed
where it took off; the COLMAP camera path closes to a few centimetres ([telemetry](telemetry.md#height-drift)).
`--close-height` removes such a drift linearly in time, only when the flight ends within 2 m (horizontally) of
where it started. The horizontal path is not changed; it agrees with COLMAP to about 0.2 m.

## Speed

| Flight | Pictures from | Time |
|---|---|---|
| Garage, 142 s | `.LRF` proxy, 143 pictures | 34 s |
| Public sample, 50 s | `.LRF` proxy, 51 pictures | 21 s |
| Public sample (orbit), 36 s | `.OSV` (no proxy), 36 pictures | 90 s |

## Not yet

- **Flight record:** DJI's flight record (`DJIFlightRecord_*.txt`, from the remote controller / goggles) adds
  the aircraft's GPS and attitude at a higher rate. Reading it needs a free DJI developer key
  ([telemetry](telemetry.md)); it will be added and checked on real files.
- The pictures are not levelled: when the drone banks, the horizon tilts.
