"""Phase 1: baseline codec A0 at several rate points on the hutong wall, 1024.

A0 = one grid at 1/4 resolution, 8-bit latents, bilinear sampling, MLP 2x64 ReLU,
latents rounded after training (no quantization-aware training yet).
Rate is changed by the channel count, and by a coarser grid for the two cheapest points.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.run import run_configs  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
points = [(8, 4), (8, 8), (4, 2), (4, 4), (4, 6), (4, 8), (4, 12), (4, 16)]  # (grid divisor, channels)
run_configs([{"codec": "A", "name": "p1_A0_d%d_c%d" % (d, c), "grids": [{"div": d, "ch": c, "bits": 8}],
              "hidden": [64, 64], "steps": STEPS} for d, c in points])
