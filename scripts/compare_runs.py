#!/usr/bin/env python3
"""Compare finished runs side by side (reads runs/<name>/state/steps.json).

Usage:  python scripts/compare_runs.py run_a run_b ...   (no names = every run in runs/)
Prints a Markdown table: settings, registration, training time, PSNR/SSIM/LPIPS, Gaussians, telemetry RMS.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def row(name: str) -> list:
    st = json.loads((RUNS / name / "state" / "steps.json").read_text(encoding="utf-8"))
    se = json.loads((RUNS / name / "state" / "settings.json").read_text(encoding="utf-8"))
    g = lambda s, k, d="–": st.get(s, {}).get("result", {}).get(k, d)  # noqa: E731
    t = lambda s: f"{st[s]['seconds'] / 60:.0f}" if s in st else "–"  # noqa: E731
    split = g("train", "eval_split", {})
    extra = " ".join(x for x in [se.get("method", "splatfacto"), se.get("ns_args", "")] if x)
    return [name, extra, str(g("sfm", "frames", g("frames", "frames"))), f"{g('sfm', 'registration_pct')}%",
            split.get("mode", "fraction") if isinstance(split, dict) else "fraction",
            t("sfm"), t("train"), str(g("eval", "psnr")), str(g("eval", "ssim")), str(g("eval", "lpips")),
            str(g("eval", "psnr_median")), str(g("export", "gaussians")), str(g("telemetry", "rms_horizontal_m"))]


def main() -> int:
    names = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir() if (p / "state" / "steps.json").exists())
    head = ["run", "training", "frames", "registered", "test split", "SfM min", "train min",
            "PSNR", "SSIM", "LPIPS", "median PSNR", "Gaussians", "horiz. RMS m"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for n in names:
        try:
            print("| " + " | ".join(row(n)) + " |")
        except (OSError, KeyError, ValueError) as e:
            print(f"| {n} | (incomplete: {type(e).__name__}) |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
