"""Run Depth Anything V2 (relative, and metric-indoor) on rendered views; save predictions next to them.
usage: python run_depth_anything.py <views dir>"""
import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

d = Path(sys.argv[1]); V = json.load(open(d / "views.json"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
for tag, name in [("rel", "depth-anything/Depth-Anything-V2-Small-hf"),
                  ("met", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")]:
    proc = AutoImageProcessor.from_pretrained(name); model = AutoModelForDepthEstimation.from_pretrained(name).to(dev).eval()
    for v in V["views"]:
        im = Image.open(d / f"{v['name']}.png").convert("RGB")
        x = proc(images=im, return_tensors="pt").to(dev)
        with torch.no_grad():
            p = model(**x).predicted_depth
        p = torch.nn.functional.interpolate(p[:, None], size=im.size[::-1], mode="bicubic", align_corners=False)[0, 0]
        np.save(d / f"{v['name']}_{tag}.npy", p.cpu().numpy().astype(np.float16))
    print(tag, "done", len(V["views"]), flush=True)
