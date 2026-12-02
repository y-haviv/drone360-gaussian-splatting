# Experiment: how well does a model fill a gap in the flight? (December 2026)

## Question

A 3D model is sharp on the flight path; the question for free navigation is how fast it degrades away from it.
An earlier hypothesis was that the flight *shape* matters: an orbit or several passes should cover the space
between cameras better than one straight line.

## Method

New evaluation split `--eval-split gap`: the 360 frames in the middle 20% of the flight are held out (all their
crops), the model is trained on the rest, and the held-out views are rendered. `drone360.offpath` reports PSNR
by distance from the nearest training camera (bands up to 16+ m, in metres from the telemetry scale). Everything
else is the normal pipeline; the "normal" column is the usual evaluation (every n-th frame held out).

## Results

| Flight | Shape | Typical distance to the scene | Normal PSNR | Gap PSNR | Drop | Gap PSNR by distance from training cameras |
|---|---|---|---|---|---|---|
| `_0001` | straight line | ~107 m above the take-off point | 35.85 | 34.28 | **-1.6** | 4-8 m: 34.3, 8-16 m: 34.4, 16+ m: 34.1 |
| `_0002` | straight line | ~49 m above the ground (~54 m above the take-off point) | 35.08 | 32.52 | **-2.6** | 2-4 m: 33.5, 4-8 m: 32.8, 8-16 m: 32.1, 16+ m: 31.6 |
| `_0033` | full orbit | ~31 m above the ground | 30.19 | 22.50 | **-7.7** | 4-8 m: 24.7, 8-16 m: 22.5, 16+ m: 21.4 |
| `_0077` | indoor, several passes | walls 2-5 m away | 27.69 | 18.97 | **-8.7** | 0-0.5 m: 22.4, 0.5-1 m: 18.6, 1-2 m: 17.3, 2-4 m: 16.6 |

<img src="../images/drone360_gap_psnr_vs_distance.png" width="640">

PSNR of the held-out views in the hidden part, relative to the normal evaluation of the same flight.

## Findings

- **The orbit does not fill the gap better than a straight line.** The flight shape is not what decides it.
- **The closer the scene, the faster quality drops away from the path.** High straight lines fill a 16 m gap
  almost perfectly (a small change of viewpoint relative to a scene 50-100 m away); indoors even a view 0.5 m
  from a camera of another pass loses 5 dB (different heading, walls a few metres away).
- The orbit (flight height ~31 m, measured from the model as the densest layer below the path) is lower than the
  lines but not close; distance explains only part of its larger drop. Moving cars and clouds in that clip also
  cost quality in every evaluation of it.
- In the orbit the geometry of the gap is right (buildings, paths, road); the loss is a semi-transparent haze in
  front of the camera and a smeared sky. Looking inward, sideways or outward makes no difference
  (22.3 / 21.9 / 23.8 dB).

  <img src="../images/drone360_gap_orbit_haze.jpg" width="640">
- **Haze test:** removing more of the transparent Gaussians lowers the gap PSNR every time
  (`cull_alpha_thresh` 0.1 / 0.2 / 0.4: 22.50 / 21.94 / 20.07 dB, 458k / 375k / 340k Gaussians): the haze is not
  made of faint Gaussians that can simply be culled.

## Practical rule for capture

The closer the scene, the denser the coverage needs to be: in a garage or a room, fly several passes at
different heights and headings, close together; high above open ground a single line is enough.
