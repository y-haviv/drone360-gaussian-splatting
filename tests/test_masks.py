"""Masks: greying the frames, mapping crop masks to images, PSNR over the kept pixels only."""
import json

import numpy as np
from PIL import Image

from drone360 import masks


def test_apply_to_frames_greys_masked_pixels_once(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(np.full((20, 40, 3), 200, np.uint8)).save(tmp_path / "frames" / "frame_0001.jpg", quality=100)
    Image.fromarray(np.full((20, 40, 3), 200, np.uint8)).save(tmp_path / "frames" / "frame_0002.jpg", quality=100)
    m = np.full((20, 40), 255, np.uint8)
    m[10:, :] = 0                                           # bottom half: ignore
    Image.fromarray(m).save(tmp_path / "masks" / "frame_0001.png")
    assert masks.apply_to_frames(tmp_path) == 1             # frame 2 has no mask: untouched
    a = np.asarray(Image.open(tmp_path / "frames" / "frame_0001.jpg"))
    assert abs(int(a[15, 20, 0]) - masks.GREY) < 4 and abs(int(a[5, 20, 0]) - 200) < 4
    assert masks.apply_to_frames(tmp_path) == 1             # second call: nothing done again
    assert abs(int(np.asarray(Image.open(tmp_path / "frames" / "frame_0002.jpg"))[15, 20, 0]) - 200) < 4


def test_assign_mask_paths_by_crop_number():
    t = {"frames": [{"file_path": "images/frame_00003.jpg"}, {"file_path": "images/frame_00001.jpg"},
                    {"file_path": "images/frame_00009.jpg"}]}
    n = masks.assign_mask_paths(t, [f"masks/frame_{k:05d}.png" for k in range(1, 9)])
    assert n == 2
    assert t["frames"][0]["mask_path"] == "masks/frame_00003.png"
    assert "mask_path" not in t["frames"][2]                # crop 9 has no mask


def test_masked_psnr_ignores_masked_pixels(tmp_path):
    (tmp_path / "renders").mkdir()
    (tmp_path / "dataset" / "masks").mkdir(parents=True)
    gt = np.full((16, 16, 3), 0.5)
    pr = gt.copy()
    pr[8:] = 0.0                                            # wrong only where masked
    Image.fromarray((np.concatenate([gt, pr], 1) * 255).astype(np.uint8)).save(tmp_path / "renders" / "eval_img_0000.png")
    m = np.full((16, 16), 255, np.uint8)
    m[8:] = 0
    Image.fromarray(m).save(tmp_path / "dataset" / "masks" / "frame_00001.png")
    t = {"frames": [{"file_path": "images/frame_00001.jpg", "mask_path": "masks/frame_00001.png"}],
         "test_filenames": ["images/frame_00001.jpg"]}
    r = masks.masked_psnr(tmp_path / "renders", t)
    assert r["views_masked"] == 1 and r["psnr_masked"] > 60  # perfect on the kept half


def test_fraction_split_matches_nerfstudio_count():
    files = [f"images/frame_{i:05d}.jpg" for i in range(1, 1892)]
    test = masks.fraction_test_files(files)
    assert len(test) == 189 and files[0] not in test and files[-1] not in test
