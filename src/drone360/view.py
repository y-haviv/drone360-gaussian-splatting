"""Open a trained run in the nerfstudio web viewer:  scripts\\windows\\view.bat <run_name>   then browse to http://localhost:7007"""
import subprocess
import sys
from pathlib import Path

from drone360.common import KIT, kit_env, ns

if len(sys.argv) < 2:
    runs = sorted(p.name for p in (KIT / "runs").glob("*") if p.is_dir()) if (KIT / "runs").exists() else []
    print("usage: scripts\\windows\\view.bat <run_name>\navailable runs: " + (", ".join(runs) or "none"))
    sys.exit(2)
rd = KIT / "runs" / sys.argv[1]
cfgs = sorted((rd / "outputs").glob("*/splatfacto/*/config.yml"))
if not cfgs:
    print(f"no trained model in {rd}")
    sys.exit(1)
print("Starting the viewer. Open http://localhost:7007 in Chrome. Stop with Ctrl+C.")
sys.exit(subprocess.call(ns("nerfstudio.scripts.viewer.run_viewer", "--load-config", str(cfgs[-1].relative_to(rd))),
                         cwd=rd, env=kit_env()))
