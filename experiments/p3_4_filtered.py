"""Phase 3, step 4: can codec B's cheap filtered path be trained?

P3.3 showed that letting the texture unit blend block-line latents and running the MLP once
("1-tap") is about 5 dB worse than decoding 4 texels and blending. Here B is trained on lookups
BETWEEN texels, with the bilinear-filtered reference as the target, so the decoder learns to
agree with the hardware filter. Rows: the same layouts with and without that training.
The first row also checks that the faster block-line code reproduces r0377 (29.08 dB).
Also logs ASTC again at three frontier mixes so the filtered-lookup column exists for ASTC.
"""
import sys

from best import TRAIN
from common import grid

sys.path.insert(0, ".")
from ntc.baseline import run_astc  # noqa: E402
from ntc.codec_b import run_b  # noqa: E402

dual = {"bl_block": 4, "bl_planes": 2, "bl_weight_bits": 2}
base = {"hidden": [16, 16], "act": "hardgelu", "noise": True, **TRAIN}
M = "textures/hutong_wall/material.json"
for c, n, p in [("12x12", "12x12", "12x12"), ("12x12", "8x8", "10x10"), ("10x10", "6x6", "10x10")]:
    run_astc(M, 1024, {"color": c, "normal": n, "packed": p}, "astc_filtered_ref_c%s_n%s_p%s" % (c, n, p))
for name, extra, grids, block in [
    ("p3_4_d2c8_dual", dual, [grid(2, 8, 8)], "4x4"),
    ("p3_4_d2c8_dual_trainfilt", {**dual, "train_filtered": True}, [grid(2, 8, 8)], "4x4"),
    ("p3_4_d1c4_free_trainfilt", {"train_filtered": True}, [grid(1, 4, 8)], "6x6"),
    ("p3_4_d2c4_dual_trainfilt", {**dual, "train_filtered": True}, [grid(2, 4, 8)], "4x4"),
]:
    run_b({**base, **extra, "name": name, "grids": grids}, [block], finetune_steps=4000, workdir="runs_cache/codec_b_" + name)
