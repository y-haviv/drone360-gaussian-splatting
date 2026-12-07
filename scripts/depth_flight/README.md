# Flying inside the model with a depth network

Scripts of the experiment in [docs/experiments/2026-12-flying-inside-the-model.md](../../docs/experiments/2026-12-flying-inside-the-model.md).
They need a trained run, its browser export with the collision map (`web_export`), and, for Depth Anything V2,
the `transformers` package (installed in a separate virtual environment on top of the project's, so the
pipeline's packages stay untouched):

```bat
env\python.exe -m venv --system-site-packages depth_venv
depth_venv\Scripts\python.exe -m pip install transformers==4.46.3
```

| Script | |
|---|---|
| `render_views.py <run> <out>` | renders views from the model along the flight path and 1-2 m to the side (RGB + the model's depth) |
| `run_depth_anything.py <views>` | Depth Anything V2 Small, relative and metric-indoor, on those views |
| `evaluate_grid.py <views> <web dir> <src> [step] [scale]` | compares with per-pixel ray casting into the collision map |
| `sim_flight.py <run> <web dir> <src> <out> da\|blind\|oracle [offset] [scale]` | the closed-loop flights (route along the aisle and 40 random short flights) |
| `sim_vm.py` | the same for `blind` / `oracle`, without a GPU |
| `plot_sim.py`, `plot_B.py` | the figures |
| `prep_scene.py <scene dir> [height]` | a SuperSplat walkable scene (`scene.ply` + `scene.voxel.json/.bin`): collision grid, flight height, random starts and routes ([report](../../docs/experiments/2026-12-public-model-flight.md)) |
| `sim_splat.py <scene dir> <out> <mode> [K]` | the closed-loop flights in that scene, rendered with gsplat; modes `blind`, `oracle`, `da`, `da_vio`, `da_tri`, `da_map`, `da_vio_map`, `calib` (see the script's docstring) |
| `plot_splat.py <scene dir> <runs> <out.png> <modes> [prefix]` | its top-view figure |

The route in `sim_flight.py` (`START_L`, `END_L`: from 22 m to 100 m along the path) is the garage flight's out leg.
