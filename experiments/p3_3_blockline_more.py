"""Phase 3, step 3: the best B so far is block-line latents with dual plane (r0377, 29.08 dB at 4.02 bpp).

Questions: (a) do anchored rounds on top let astcenc use its richer modes? (b) is B limited by the
small MLP or by the latents? (c) B's rate curve at 2 and 6 bpp.
Usage: p3_3_blockline_more.py a|b|c ...
"""
import sys

from best import TRAIN
from common import grid

sys.path.insert(0, ".")
from ntc.codec_b import run_b  # noqa: E402

dual = {"bl_block": 4, "bl_planes": 2, "bl_weight_bits": 2}
base = {"hidden": [16, 16], "act": "hardgelu", "noise": True, **TRAIN, **dual}
for what in sys.argv[1:]:
    if what == "a":
        run_b({**base, "name": "p3_3_d2c8_dual_rounds", "grids": [grid(2, 8, 8)]}, ["4x4"], finetune_steps=4000,
              rounds=3, round_steps=4000, anchor_weight=0.1, workdir="runs_cache/codec_b_p33a")
    if what == "b":
        run_b({**base, "name": "p3_3_d2c8_dual_mlp64", "grids": [grid(2, 8, 8)], "hidden": [64, 64]}, ["4x4"],
              finetune_steps=4000, workdir="runs_cache/codec_b_p33b")
    if what == "c":
        for ch in (4, 12):
            run_b({**base, "name": "p3_3_d2c%d_dual" % ch, "grids": [grid(2, ch, 8)]}, ["4x4"], finetune_steps=4000,
                  workdir="runs_cache/codec_b_p33c%d" % ch)
