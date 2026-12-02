"""Phase 5: ASTC curves at native size for the three materials (CPU only, safe to run beside training).

size None = the files as they are on disk: hutong 2048, stand-in 2048, hutong 4096.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.baseline import UNIFORM, run_astc  # noqa: E402
from ntc.frontier import run_frontier  # noqa: E402

for manifest in ["textures/hutong_wall/material.json", "textures/standin_bricks/material.json",
                 "textures/hutong_wall_4k/material.json"]:
    for b in UNIFORM:
        run_astc(manifest, None, {"color": b, "normal": b, "packed": b}, "astc_" + b)
    run_frontier(manifest, None)
