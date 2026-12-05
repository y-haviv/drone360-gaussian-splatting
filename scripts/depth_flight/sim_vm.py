"""Run sim_flight.py without the renderer (modes blind / oracle only), on any CPU machine.
usage: python sim_vm.py <run dir> <collision web dir> <repo src> <out dir> <blind|oracle> [offset_m=4.0]"""
import math
import os
import sys

RUN, CW, SRC, OUT, MODE = sys.argv[1:6]
OFF = sys.argv[6] if len(sys.argv) > 6 else "4.0"
os.makedirs(OUT + "/frames", exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "sim_flight.py")).read().replace("import numpy as np, torch", "import numpy as np")
head, rest = src.split("# renderer and depth network")
sys.argv = ["sim_flight.py", RUN, CW, SRC, OUT, MODE, OFF]
g = {"__file__": "sim_flight.py"}
exec(head, g)
g.update(W=256, H=192, FOV=90.0)
g["FX"] = 128 / math.tan(math.radians(45))
g["render"] = lambda p, yaw: None
exec(rest[rest.index("def depth_oracle"):rest.index("SECTORS = 9")], g)
exec(rest[rest.index("SECTORS = 9"):], g)
