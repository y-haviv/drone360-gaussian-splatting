# Indoor flight through a building: map and planned route

**Question.** Can one indoor 360 flight through the corridors of a building, with no GPS, be turned into a
map that a drone can plan a route on?

**Answer.** Yes. 96% of the images were placed in one model, the camera path agrees with the drone's own
telemetry to 0.66 m RMS over 238 m, and a route planned on the model's collision map visits the four farthest
places of the flight and returns in 131 m (the flight took 238 m), keeping away from the walls better than the
flight itself did.

## The flight

| | |
|---|---|
| Drone | DJI Avata 360, one file of 6 min 46 s |
| Path | 238 m (telemetry), through corridors on two floors; down one floor by a staircase and back |
| GPS | none (indoors) |
| Closure | landed 0.7 m from the take-off point |
| Scene | narrow corridors with doors, offices seen through open doors, a staircase |

## Mapping

The standard pipeline (`run.bat`, one frame every 0.9 s, 8 crops per frame), with two changes made by the
pipeline itself or forced by the hardware:

| Step | Result | Time |
|---|---|---|
| Frames | 451 panoramas (one every 0.9 s) | 81 s |
| Camera poses, first try | 3,164 / 3,608 crops registered (87.7%); the last 30 s (the climb back and the landing) missing | 3.9 h |
| Camera poses, automatic retry at 0.6 s | **5,199 / 5,408 (96.1%)**, one model | 5.1 h |
| Training | every second panorama (2,274 crops), 30k iterations | 68 min |
| Evaluation | 327 held-out crops (every 8th training panorama): **PSNR 24.1 dB**, SSIM 0.852, LPIPS 0.335; worst 14.0, median 24.1, best 34.3 dB | 3 min |
| Telemetry | **0.66 m RMS** (horizontal 0.57 m, vertical 0.33 m), scale 3.39 m per COLMAP unit | 30 s |

- **Memory.** Training on all the registered crops (960 x 960) stopped at once: the image cache did not fit in the
  laptop's memory (`CUDA error: out of memory` in `pin_memory`). Dropping every second panorama with
  `--eval-split custom` (`state/split.json`) left 1.2 s between the training panoramas and kept the poses of
  the 96% model ([pipeline: troubleshooting](../drone360/pipeline.md#troubleshooting)).
- **Quality.** 24.1 dB is below the garage (28.1 dB): the corridors are narrow and the camera passes close to
  walls and door frames, where quality drops fastest away from the path ([gap test](2026-12-gap-test.md)).
  In the worst views a wall or the floor right next to the camera is blurred.
- **The height is right.** The model goes down about 2.7-3 m at 295 s and back up at 380 s, as the telemetry
  does (2.2 m). The two disagree by 0.33 m RMS, at most 1.1 m at the end of the flight.

| COLMAP vs telemetry | Height: COLMAP vs telemetry |
|---|---|
| <img src="../images/drone360_building_colmap_vs_telemetry.png" width="380"> | <img src="../images/drone360_building_height_vs_colmap.png" width="420"> |

This flight showed an error in the comparison with the telemetry: the telemetry was used as north-east-up, a
left-handed frame, so the fit had to mirror one axis, and on a nearly level flight it mirrored the height
(here 2.3 m RMS, with the height upside down). The comparison now uses east-north-up; the earlier flights
were measured again: none changed by more than 0.01 m for the worse, and level flights improved (garage
0.86 -> 0.44 m; [telemetry](../drone360/telemetry.md#validation-against-colmap)).

## Collision map

Written by `web_export` as for the garage ([flying inside the model](2026-12-flying-inside-the-model.md)):
567,438 solid voxels of 0.2 m (107 KB). 99.5% of the level rays from the flown path hit a wall within 40 m:
the corridors are closed. Before the flown path was cleared, 26% of its points had a solid voxel within
0.25 m: the doorways and the staircase are narrow for a 0.2 m map.

## Planned route

`scripts\windows\route.bat <run>` (`python -m drone360.route`) plans a mission on the collision map: from the
take-off point to the four places of the flown path that are farthest apart (in the order the drone reached
them) and back.

- A* on the map's own 0.2 m grid; a voxel is free when no solid voxel is within 0.2 m of it; the flown path is
  always free (the drone was there) and heights stay in the band the drone flew in.
- Steps closer than 0.5 m to a wall cost up to 5 times more, so the route keeps to the middle of corridors and
  doorways; the voxel path is then shortened by straight segments that never come closer to the walls than the
  part they replace.

<p align="center">
  <img src="../images/drone360_building_route.png" width="760" alt="Floor plan at flight height with the flown path and the planned route">
  <br><em>Walls at flight height (grey), the flown path (yellow), the planned route (blue), take-off (green) and the four goals.</em>
</p>

| Leg | Planned | Flown between the same points |
|---|---|---|
| take-off -> 1 | 28.8 m | 38.6 m |
| 1 -> 2 | 40.4 m | 42.5 m |
| 2 -> 3 | 34.8 m | 126.6 m (side corridors) |
| 3 -> 4 | 11.5 m | 14.1 m |
| 4 -> take-off | 15.1 m | - |
| **Total** | **130.7 m** | 238.1 m (whole flight) |

Distance from the walls of the collision map, sampled every 0.1 m: median 0.60 m for both; closer than 0.3 m
on **1.7%** of the route and 10.1% of the flown path; never closer than 0.2 m. Planning takes about a minute
on a CPU. The route is added to the browser viewer ("Show path": the flown path in yellow, the route in blue).

## Limits

- The route is only as good as the map: where the model is blurred (away from the path, around corners) the
  walls are thick or have holes, and the route was not flown by a real drone.
- People who were in the offices are part of the model; people who moved are blurred.
- The building's other parts that the drone did not see are not in the map.
