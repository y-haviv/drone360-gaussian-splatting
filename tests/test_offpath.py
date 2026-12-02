"""Quality-versus-distance analysis on a small synthetic run folder."""
import json

import numpy as np
from PIL import Image

from drone360 import offpath


def test_analyse_bands(tmp_path):
    rd = tmp_path / "run"
    (rd / "dataset").mkdir(parents=True)
    (rd / "state").mkdir()
    (rd / "renders").mkdir()
    pose = lambda x: [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    frames = [{"file_path": f"images/frame_{i:05d}.jpg", "transform_matrix": pose(x)}
              for i, x in enumerate([0.0, 0.1, 0.2, 0.3, 0.6, 3.0], start=1)]
    t = {"frames": frames, "train_filenames": [f["file_path"] for f in frames[:3]],
         "test_filenames": [f["file_path"] for f in frames[3:]]}
    (rd / "dataset" / "transforms.json").write_text(json.dumps(t))
    (rd / "state" / "steps.json").write_text(json.dumps({"telemetry": {"result": {"scale_m_per_colmap_unit": 2.0}}}))
    rng = np.random.default_rng(0)
    for i, noise in enumerate([0.01, 0.05, 0.2]):          # held-out views 0.2 m, 0.8 m, 5.6 m from training
        gt = rng.uniform(0.2, 0.8, (16, 16, 3))
        pr = np.clip(gt + rng.normal(scale=noise, size=gt.shape), 0, 1)
        Image.fromarray((np.concatenate([gt, pr], 1) * 255).astype(np.uint8)).save(rd / "renders" / f"eval_img_{i:04d}.png")
    res = offpath.analyse(rd)
    assert res["views"] == 3 and res["metres"]
    by_band = {b["from_m"]: b for b in res["bands"]}
    assert [by_band[b]["views"] for b in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)] == [1, 1, 0, 0, 1, 0, 0]
    assert by_band[0.0]["psnr_mean"] > by_band[0.5]["psnr_mean"] > by_band[4.0]["psnr_mean"]
