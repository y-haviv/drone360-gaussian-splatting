"""Held-out image selection written into transforms.json."""
import json

from drone360.run_experiment import apply_eval_split


def make_transforms(path, frames=10, crops=8):
    t = {"frames": [{"file_path": f"images/frame_{i:05d}.jpg", "transform_matrix": []}
                    for i in range(1, frames * crops + 1)],
         "test_filenames": ["stale"]}
    path.write_text(json.dumps(t))


def test_leg_split_by_flight_half(tmp_path):
    p = tmp_path / "transforms.json"
    make_transforms(p)
    r = apply_eval_split(p, "leg", 8)
    t = json.loads(p.read_text())
    assert r == {"mode": "leg", "train_images": 40, "test_images": 40}
    assert t["train_filenames"][-1] == "images/frame_00040.jpg"     # all 8 crops of frames 1-5
    assert t["test_filenames"][0] == "images/frame_00041.jpg"
    assert t["val_filenames"] == t["test_filenames"]


def test_fraction_split_removes_lists(tmp_path):
    p = tmp_path / "transforms.json"
    make_transforms(p)
    assert apply_eval_split(p, "fraction", 8) == {"mode": "fraction"}
    assert "test_filenames" not in json.loads(p.read_text())


def test_gap_split_holds_out_the_middle(tmp_path):
    p = tmp_path / "transforms.json"
    make_transforms(p, frames=10)
    r = apply_eval_split(p, "gap", 8)
    t = json.loads(p.read_text())
    assert r == {"mode": "gap", "train_images": 64, "test_images": 16}
    assert t["test_filenames"][0] == "images/frame_00033.jpg"       # 360 frames 5 and 6 of 10
    assert t["test_filenames"][-1] == "images/frame_00048.jpg"
    assert "images/frame_00032.jpg" in t["train_filenames"] and "images/frame_00049.jpg" in t["train_filenames"]
