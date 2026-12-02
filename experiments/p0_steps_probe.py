"""Phase 0 probe: how many steps does the baseline need? Sets the step budget for the sweeps."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.run import run_configs  # noqa: E402

base = {"codec": "A", "grids": [{"div": 4, "ch": 8, "bits": 8}], "hidden": [64, 64]}
run_configs([{**base, "name": "p0_steps_%d" % s, "steps": s, "curve_path": "results/curves/p0_steps_%d.json" % s}
             for s in (1000, 2000, 4000, 8000, 16000)])
