# Autonomous flight in public models with collision geometry

**Question.** In a sharp Gaussian Splatting model that comes with its own collision geometry, can a drone that sees
only images rendered from the model fly by Depth Anything V2 alone, without hitting anything, and follow a route?

**Answer.** Yes, once the depth of every image gets its scale from a few points of known distance (as visual-inertial
odometry gives a real drone). Then, in three scenes, the virtual drone completed every test route (41 of 41, 77 of 77
and 105 of 105 waypoints) and hit something on at most 1 of 40 random flights. With one fixed scale, as in the car
park ([flying inside the model](2026-12-flying-inside-the-model.md)), it reached 27 of 41, 49 of 77 and 78 of 105.
A simple obstacle memory did not help, and a simple image tracker did not measure the scale well enough (see below).

Code: [scripts/depth_flight](../../scripts/depth_flight) (`prep_scene.py`, `sim_splat.py`, `plot_splat.py`) and the
reader for the collision format, `src/drone360/supersplat_voxels.py` (tests: `tests/test_supersplat_voxels.py`).

## The scenes

The first scene is "Reading Room" by ethan3111 on [SuperSplat](https://superspl.at/scene/9d370db9), CC BY 4.0: a model trained from
photos of an action camera, 5.7 million Gaussians, several connected rooms with tall shelves, tables, chairs and
doorways. It is published as a walkable scene with a collision grid made by SuperSplat's tools
(`scene.voxel.json` + `scene.voxel.bin`, a sparse voxel octree of 5 cm voxels; format described in the
[splat-transform documentation](https://developer.playcanvas.com/user-manual/splat-transform/voxel-format/)).
The splats were converted to PLY with `splat-transform meta.json scene.ply`.

The grid matches the splats: all of 200,000 sampled opaque Gaussian centres fall in solid voxels after the 180 deg
rotation about z between the grid's frame (format 1.1) and the splats' frame, as the specification states (55%
without it). In the splats' frame up is -y. At 1.2 m above the floor, 120 m2 is more than 0.6 m from any obstacle.
A hangar was not used: its collision file on the server is shorter than its header says.

The second scene is "Tucson Military Vehicle Museum, Arizona" by tosolini on
[SuperSplat](https://superspl.at/scene/e15bf2d0), CC BY 4.0: an exhibition hall of about 54 x 80 m with rows of
tanks, trucks and other vehicles, a layout much like the car park. It was captured with an XGRIDS PortalCam and is
published in six levels of detail (`lod-meta.json`); level 1 (6.9 million Gaussians, 13 chunks) was merged with
`splat-transform ... -H 0 scene.ply` (colour without view dependence, to fit a laptop GPU). Frame check: 99.97% of
sampled opaque centres in solid voxels; 598 m2 free 0.6 m from obstacles at flight height.

The third scene is "Kulturlokschuppen" by simonbethke on [SuperSplat](https://superspl.at/scene/1c7ac632), CC BY 4.0:
a historic locomotive depot, a large open yard surrounded by engine sheds (level of detail 1, 5.0 million Gaussians,
2606 m2 free at flight height). It is the most open scene and serves as a control. A computer museum
(superspl.at/scene/04ff1ba2) was not used: only 36 m2 is free at flight height.

<img src="../images/drone360_public_model_views.jpg" width="640">

*Images the virtual drone rendered on one route.*

## Setup

The controller is the one of the car park experiment: nine sectors of the horizon band, turn toward the free sector
closest to the goal, stop below 0.6 m, keep 1.5 m clear, anti-dither and turn-around escape. Images are rendered
from the splats with gsplat (256x192, 90 deg); the voxels only judge collisions. Steps of 0.25 m.

- Test B (safety): 40 random starting points and directions, goal 10 m straight ahead, 60 steps.
- Test A (navigation): 6 routes planned with A* through the free space (15-21 m in the Reading Room, 19-57 m in the
  museum, 16-78 m in the depot), a waypoint every 3 m, reached within 1 m.

Depth Anything V2 Metric-Indoor Small needs a factor of 1.09 in the Reading Room and 0.70 in the museum (median of
true / network on 60 random views; per view 0.79-1.56 and 0.44-1.17, 10th-90th percentile) and 0.80 in the depot
(0.53-1.78). In the car park: 0.42.

Each cell: random flights with a collision · waypoints reached (routes completed of 6).

| Drone | Reading Room | Museum | Locomotive depot |
|---|---|---|---|
| Blind (flies straight at the goal) | 39/40 · 41/41 (6) | 35/40 · 77/77 (6) | 12/40 · 105/105 (6) |
| Depth Anything, one fixed scale | 13/40 · 27/41 (2) | 3/40 · 49/77 (3) | 4/40 · 78/105 (5) |
| Depth Anything, scale of every image from 30 points, 5% noise | **1/40 · 41/41 (6)** | **1/40 · 77/77 (6)** | **0/40 · 105/105 (6)** |
| same, from only 10 points with 15% noise | 0/40 · 41/41 (6) | 0/40 · 77/77 (6) | 0/40 · 105/105 (6) |
| Depth Anything, scale and obstacle memory | 6/40 · 41/41 (6) | 2/40 · 73/77 (5) | |
| Depth Anything, obstacle memory, fixed scale | 20/40 · 30/41 (3) | | |
| True depth (upper bound) | 0/40 · 34/41 (5) | 0/40 · 77/77 (6) | 0/40 · 105/105 (6) |

The blind drone flies on through obstacles; its routes run through free space, so it completes them.

<img src="../images/drone360_public_model_flight.png" width="900">

*Reading Room, top view at flight height (grey = solid). Upper row: the 40 short flights (red = hit something).
Lower row: the six routes (green crosses = waypoints; red = not completed). From left: blind, fixed scale, scale from
sparse points, true depth.*

<img src="../images/drone360_public_model_flight_museum.png" width="900">

*The same for the museum.*

<img src="../images/drone360_public_model_flight_depot.png" width="900">

*The same for the locomotive depot.*

**Scale from sparse points.** In every image, 30 random pixels get their true depth from the collision grid, with 5%
noise, and the image is scaled by the median ratio to the network's depth. This stands for the few tracked points
whose distance a real drone knows from its own motion (visual-inertial odometry). The factor it finds changes by
more than two between images (0.69-1.81 in the Reading Room, 10th-90th percentile): the network sees the layout of the room well, but
not its overall scale. This is the problem that trapped the drone in the car park.

**Obstacle memory.** A 2D log-odds map at flight height (0.1 m cells) collects the horizon band of every depth image;
the clearance of a sector is the smaller of the image's and the map's. With a fixed scale it stores walls in wrong
places; with the corrected scale it still adds collisions (6 against 1 in the Reading Room, 2 against 1 in the museum). In this simple form it is not worth it for
short flights.

**Safety distance.** In the Reading Room the true-depth drone stopped at the start of one route, where the passage is narrower than its
1.5 m safety distance. With 1.0 m (`SIM_SAFE_SCALE=0.667`): true depth 0/40 and 41/41 (6); fixed scale 17/40 and
27/41 (2); scale from sparse points 0/40 and 41/41 (6), with 1 collision on the routes.

## Scale from the images alone

The points of known distance above are emulated from the collision grid. Mode `da_tri` measures the scale from the
drone's own images and motion only: corners are tracked from image to image (Lucas-Kanade, forward-backward check
< 0.5 px), triangulated with the drone's known motion once seen from 0.4 m apart with 3 deg of parallax, and banked as
3D points that are found again after a turn by their 7x7 patch (normalised correlation > 0.9). An image gets a scale
when at least 8 points agree (median absolute deviation of the log ratios < 0.2); the scale is averaged over time in
log space, and a jump of more than 2x needs two images in a row. It starts from the network's own metric output
(K = 1.0), so nothing comes from the ground truth.

On 720 Reading Room images (`da_vio_diag`) this scale agreed with the true one to 8% (median |log| error), against 22%
for one fixed scale, but only in a third to a half of the images: the tracks are lost when the drone turns 25 deg
between images. The rendered surfaces also lie about 5% behind the collision grid's surfaces (median of gsplat's
expected depth / grid depth, 1.06 and 1.05 in the two scenes), so a scale measured from images is slightly
optimistic for this judge.

| Scale | Reading Room: flights with a collision | Reading Room: waypoints | Museum: flights with a collision | Museum: waypoints |
|---|---|---|---|---|
| network's own metric output (K = 1.0) | 7 / 40 | 31 / 41 | 11 / 40 | 68 / 77 |
| from the images (`da_tri`) | 13 / 40 | 27 / 41 | 11 / 40 | 75 / 77 |
| from the images, x0.9 safety factor (`TRI_SAFETY=0.9`) | 11 / 40 | 27 / 41 | 7 / 40 | 49 / 77 |
| from points of known distance (emulated odometry) | 1 / 40 | 41 / 41 | 1 / 40 | 77 / 77 |

A scale that is right on average but missing in half of the images does not prevent collisions. The next step is a
full visual-inertial odometry, which keeps its tracks through turns with the gyroscope and keeps a persistent map.

**Limits.** The scale points of the best result are emulated from the collision grid, not measured by a real
odometry; the drone is a point that moves in a plane at a fixed height; three scenes. The runs are deterministic (a
repeat gave identical numbers).
