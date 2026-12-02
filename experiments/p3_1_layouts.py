"""Phase 3, step 1: codec B (latents stored as ASTC textures), sweep of latent layouts and block sizes.

Each layout is trained once with raw 8-bit latents and a small MLP (2 hidden layers of 16, hard GELU:
the best decoder under about 1,100 multiply-adds in P2.7). Then for every ASTC block size:
compress the latent textures, fine-tune the MLP, measure.
No positional encoding and bilinear reads only: B must work at any UV through the hardware filter.
The last layout breaks that rule on purpose (4 point fetches + positional encoding, like codec A)
to see what ASTC as a pure container for A-style latents would give.
Usage: p3_1_layouts.py [layout ...]
"""
import sys

from best import TRAIN
from common import grid

sys.path.insert(0, ".")
from ntc.codec_b import run_b  # noqa: E402

BLOCKS = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"]
LAYOUTS = {
    "d2c4": ([grid(2, 4, 8)], {}),                      # one RGBA texture at half resolution
    "d2c8": ([grid(2, 8, 8)], {}),                      # two at half resolution
    "d2c4_d4c4": ([grid(2, 4, 8), grid(4, 4, 8)], {}),  # half + quarter
    "d2c4_d8c4": ([grid(2, 4, 8), grid(8, 4, 8)], {}),
    "d4c8": ([grid(4, 8, 8)], {}),
    "d1c4": ([grid(1, 4, 8)], {}),                      # one RGBA texture at full resolution
    "d1c4_d4c4": ([grid(1, 4, 8), grid(4, 4, 8)], {}),
    "d2c8_point4": ([grid(2, 8, 8, concat=True)], {"posenc": True}),
}
for key in sys.argv[1:] or list(LAYOUTS):
    grids, extra = LAYOUTS[key]
    run_b({"name": "p3_1_" + key, "grids": grids, "hidden": [16, 16], "act": "hardgelu", "noise": True, **TRAIN, **extra},
          BLOCKS, finetune_steps=4000, workdir="runs_cache/codec_b_" + key)
