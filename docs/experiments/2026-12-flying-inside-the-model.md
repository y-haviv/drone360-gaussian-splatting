# Flying inside the model: solid walls and a depth network

**Question.** Can a drone (or a person in the viewer) fly *inside* the 3D model without passing through walls,
and can a monocular depth network, seeing only pictures rendered from the model, find the obstacles despite the
model's blur away from the flight path?

**Answer.** Yes for both, with one limit. A collision map built from the model closes the car park on 99% of
straight flights from the path. Depth Anything V2, looking only at rendered pictures, avoids obstacles on 38 of 40
random flights (a drone that does not look: 4 of 40). It cannot yet *navigate* the whole aisle on its own: its
metric scale jumps from one view to the next, so it sometimes sees "blocked everywhere" and turns in circles.

Data: the garage model (160 frames, 30k iterations, `e6_dense_full`). Code: `src/drone360/collision.py`, the
viewer, and [scripts/depth_flight](../../scripts/depth_flight).

## 1. A collision map from the model

The model is a cloud of Gaussians, not a surface, so solid space is marked on a 0.2 m voxel grid:

1. a voxel is solid when it holds the centre of an opaque (> 0.5) and small (< 1 m) Gaussian;
2. groups of fewer than 50 touching solid voxels are dropped (floaters);
3. holes in the floor and ceiling are closed: per vertical column, the floor is the highest solid voxel below the
   flight height and the ceiling the lowest above it; columns without one take the lower floor / higher ceiling
   of their neighbours (the ceiling only when most columns near the path have one, i.e. indoors);
4. the solid space is grown by one voxel (thin walls);
5. a 0.25 m tube around the flown path is cleared: the drone was there.

<img src="../images/drone360_collision_map.png" width="520">

*The map at flight height: walls, rows of parked cars, and the pillar the drone looped around (before step 3).*

The map adds 256 KB to the browser export. In the viewer, walls are solid in free flight: a move that would come
within 0.5 m of solid space keeps only its free part, so the camera slides along walls (`X` turns walls off,
`B` shows the obstacles around the camera).

**Checks.** Straight flights from every second path point in 108 directions, counted as leaks when they hit
nothing within 60 m:

| Directions | Leaks without step 3 | Leaks with step 3 |
|---|---|---|
| 72 level | 3.4% | **0.9%** |
| 18 at 60 deg down (floor) | 17.8% | **0.1%** |
| 18 at 60 deg up (ceiling) | 8.4% | **0%** |

Step 3 does not close free space: the median free distance of level flights stays 7.0 m, and floor-to-ceiling
around the path is 2.3 m (a car park). In the browser, flying at a wall stops the camera, flying with walls off
passes through, and the camera can fly over a parked car and stop at the wall behind it. Stopping 0.2 m from the
voxels left the view inside the blur in front of a wall (the model is weak there), hence the 0.5 m clearance.
The viewer's lookup gives the same answer as the Python map on 760 test points. Tests: `tests/test_collision.py`.

## 2. Depth Anything V2 on pictures rendered from the model

480 views were rendered from the model (512x384, 90 deg): at each of the 160 frame positions looking along the
path, and 1 m and 2 m to the side. Depth Anything V2 Small (relative and metric-indoor) ran on each; the reference
is per-pixel ray casting into the collision map.

<img src="../images/drone360_depth_examples.png" width="760">

*Rendered view, reference depth, Depth Anything (metric, one fixed scale), the model's own rendered depth.*

| Offset from the path | Relative model, aligned per image (d1 / AbsRel) | Metric model x0.42 (d1 / AbsRel) | Model's own depth | Distance straight ahead: metric model | ... model's own depth |
|---|---|---|---|---|---|
| 0 m | 0.54 / 0.29 | 0.46 / 0.33 | 0.38 / 1.30 | 0.73 m off | 0.98 m off |
| 1 m | 0.47 / 0.35 | 0.44 / 0.37 | 0.38 / 1.27 | 0.70 m off | 1.09 m off |
| 2 m | 0.48 / 0.32 | 0.23 / 0.46 | 0.32 / 1.93 | 0.98 m off | 1.14 m off |

The metric model is off by a constant factor (it does not know the 90 deg field of view); with one fixed factor
(0.42, calibrated on the path) its distance to what is straight ahead is within ~0.7 m, closer than the depth
the model itself renders (speckled by floaters; the floor reads far). The pixel scores are pessimistic: the
reference is coarse (0.2 m voxels, grown, filled floor).

## 3. A simulated drone steering only by the network

Each 0.25 m step: render a 256x192 view from the model, run Depth Anything (metric, x0.42), take the nearest
obstacle in 9 image sectors of the horizon band, turn toward the sector closest to the goal that is clear
(>= 1.5 m), move if the centre is clear (>= 0.6 m). The collision map is only the judge. For comparison, a drone
that flies straight at the goal ("blind", it flies on through walls to count every crash) and one that steers by
the map's true depth ("true depth", the upper bound).

**Test B, safety: 40 short flights** from random path points in random directions, goal 15 m ahead:

<img src="../images/drone360_depth_flight_random.png" width="900">

| Drone | Flights with a collision |
|---|---|
| Blind | 36 of 40 |
| **Depth Anything only** | **2 of 40** |
| True depth | 0 of 40 |

**Test A, navigation:** along the aisle (78 m of path), 10 waypoints every 8 m shifted up to 4 m sideways:

<img src="../images/drone360_depth_flight_route.png" width="520">

| Drone | Waypoints reached | Collisions |
|---|---|---|
| True depth | 10 of 10 (101 m flown) | 0 |
| Blind | 10 of 10 (the route has no blocking obstacle) | 0 |
| **Depth Anything only** | **3-5 of 10** in every version | **0** |

**Why it gets stuck.** The network's overall scale jumps between neighbouring views: turning 25 deg moved every
sector from 0.8 m to 4.5 m at once, and the raw depth of similar views ranged from 2 m to 13 m. A flat wall
without texture reads 0.7 m when it is 3.5 m away. The controller then sees "blocked everywhere" and dithers.

| Tried | Result |
|---|---|
| Fixed scale 0.42 / 0.6 / 0.8 / 1.0 | no gain in waypoints; collisions in test B 1-3 of 40 |
| Rescale every view by the floor (known height above it, as a drone's downward sensor gives) | scale unstable (0.26-5), 8 of 40 collisions: rejected |
| Temporal smoothing of the overall depth + a rule against turning back and forth | moves more (5 of 10), still trapped; kept |

Next ideas (not tried): the relative model with the scale from the drone's own motion (odometry), fine-tuning on
rendered views, a memory of free space already seen.
