"""Phase 3, step 2: make the latents survive ASTC. Step 1 showed naive latents lose about 9 dB.

Three ideas, all on two RGBA latent textures at half resolution (4.0 bpp at ASTC 4x4):
  rounds   : after the first compress, train latents + MLP again with a penalty that keeps the
             latents near their ASTC-decoded values, compress again, fine-tune. Repeat.
  widenoise: train with wide uniform noise on the latents as a crude stand-in for ASTC's error.
  blockline: train the latents directly as "two endpoint colors per block + one weight per texel",
             the form an ASTC block stores (ntc/blockline.py).
Usage: p3_2_improve.py rounds|widenoise|blockline ...
"""
import sys

from best import TRAIN
from common import grid

sys.path.insert(0, ".")
from ntc.codec_b import run_b  # noqa: E402

base = {"hidden": [16, 16], "act": "hardgelu", "noise": True, **TRAIN}
two_half = [grid(2, 8, 8)]
for what in sys.argv[1:]:
    if what == "rounds":
        for aw in (0.1, 1.0):
            run_b({**base, "name": "p3_2_rounds_aw%g" % aw, "grids": two_half}, ["4x4"], finetune_steps=4000,
                  rounds=4, round_steps=4000, anchor_weight=aw, workdir="runs_cache/codec_b_rounds%g" % aw)
    if what == "widenoise":
        for amp in (0.05, 0.2):
            run_b({**base, "name": "p3_2_widenoise%g" % amp, "grids": two_half, "noise_amp": amp}, ["4x4"],
                  finetune_steps=4000, workdir="runs_cache/codec_b_wn%g" % amp)
    if what == "blockline":
        for name, grids, bl, blocks in [
            ("d2c8_bl4", two_half, {"bl_block": 4}, ["4x4", "5x5", "6x6"]),
            ("d2c8_bl4_dual", two_half, {"bl_block": 4, "bl_planes": 2, "bl_weight_bits": 2}, ["4x4"]),
            ("d2c4_bl4", [grid(2, 4, 8)], {"bl_block": 4}, ["4x4"]),
            ("d2c12_bl4", [grid(2, 12, 8)], {"bl_block": 4}, ["4x4"]),
            ("d2c8_bl8", two_half, {"bl_block": 8}, ["8x8"]),
            ("d1c4_bl8", [grid(1, 4, 8)], {"bl_block": 8}, ["8x8"]),
            ("d1c8_bl8", [grid(1, 8, 8)], {"bl_block": 8}, ["8x8"]),
            ("d1c4_bl4", [grid(1, 4, 8)], {"bl_block": 4}, ["4x4"]),
        ]:
            run_b({**base, "name": "p3_2_" + name, "grids": grids, **bl}, blocks, finetune_steps=4000,
                  workdir="runs_cache/codec_b_" + name)
