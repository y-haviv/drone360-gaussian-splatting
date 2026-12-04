import numpy as np

from drone360 import collision


def box_room(size=10.0, height=3.0, step=0.1):
    """Gaussian centres on the walls, floor and ceiling of a closed box room."""
    g = np.arange(0, size + 1e-9, step)
    h = np.arange(0, height + 1e-9, step)
    pts = []
    for a in g:
        for z in h:
            pts += [(a, 0, z), (a, size, z), (0, a, z), (size, a, z)]
        for b in g:
            pts += [(a, b, 0), (a, b, height)]
    return np.array(pts, float)


def test_closed_room_is_closed_and_path_is_free():
    xyz = box_room()
    path = np.array([[2.0, 5.0, 1.5], [5.0, 5.0, 1.5], [8.0, 5.0, 1.5]])
    floater = np.array([[5.0, 5.05, 1.55]])            # one stray Gaussian right on the path
    xyz = np.vstack([xyz, floater])
    n = len(xyz)
    grid, origin, st = collision.build(xyz, np.full(n, 0.9), np.full(n, 0.05), path, [0, 0, 1], voxel=0.2)
    assert st["ray_hit_pct"] == 100.0 and st["ceiling_hit_pct"] == 100.0 and st["floor_hit_pct"] == 100.0
    idx = np.floor((path - origin) / st["voxel_m"]).astype(int)
    assert not grid[tuple(idx.T)].any()                 # the flown path is free
    wall = np.floor((np.array([0.0, 5.0, 1.5]) - origin) / st["voxel_m"]).astype(int)
    assert grid[tuple(wall)]                            # a wall is solid


def test_faint_and_huge_gaussians_are_not_obstacles():
    xyz = box_room()
    n = len(xyz)
    path = np.array([[5.0, 5.0, 1.5], [6.0, 5.0, 1.5]])
    grid, _, st = collision.build(xyz, np.full(n, 0.1), np.full(n, 0.05), path, [0, 0, 1])
    assert st["solid_voxels"] == 0
    grid, _, st = collision.build(xyz, np.full(n, 0.9), np.full(n, 5.0), path, [0, 0, 1])
    assert st["solid_voxels"] == 0


def test_encode_decode_round_trip():
    rng = np.random.default_rng(1)
    grid = rng.random((7, 5, 3)) > 0.6
    data, head = collision.encode(grid, np.zeros(3), 0.2)
    assert (collision.decode(data, head) == grid).all()


def test_holes_in_floor_and_ceiling_are_closed():
    xyz = box_room()
    hole = (np.abs(xyz[:, 0] - 5) < 1.5) & (np.abs(xyz[:, 1] - 5) < 1.5) & ((xyz[:, 2] == 0) | (xyz[:, 2] == 3.0))
    xyz = xyz[~hole]                                   # a 3 x 3 m hole in the floor and in the ceiling
    n = len(xyz)
    path = np.array([[2.0, 5.0, 1.5], [5.0, 5.0, 1.5], [8.0, 5.0, 1.5]])
    grid, origin, st = collision.build(xyz, np.full(n, 0.9), np.full(n, 0.05), path, [0, 0, 1], grow_steps=0)
    assert st["floor_filled"] > 0 and st["ceiling_filled"] > 0
    v = st["voxel_m"]
    col = np.floor((np.array([5.0, 5.0, 0.0]) - origin) / v).astype(int)
    column = grid[col[0], col[1], :]
    assert column[: col[2] + 2].any() and column[col[2] + 3:].any()   # floor and ceiling under / over the hole
