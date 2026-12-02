"""Phase 5: confirm runs at native size, at three rates matched to ASTC frontier points.

Usage: p5_2_confirm.py MATERIAL WHAT [WHAT ...]
  MATERIAL: hutong2k | standin2k | hutong4k
  WHAT:     quality | mobile (codec A, rates set by channel count 5 / 8 / 12 = about 2.5 / 4 / 6 bpp)
            b (codec B, 1 / 2 / 3 latent textures = about 2 / 4 / 6 bpp)
            add ":8" to run only one rate, e.g. quality:8 or b:8
The 4 bpp runs keep their decoded maps in results/decoded/ for the crop figures.
"""
import os
import sys

from best import HUTONG_2K, HUTONG_4K, KW, MOBILE, MODEL, QUALITY, STANDIN_2K, TRAIN
from common import cfg, grid

sys.path.insert(0, ".")
from ntc.codec_b import run_b  # noqa: E402
from ntc.run import run_one  # noqa: E402

MATERIALS = {"hutong2k": HUTONG_2K, "standin2k": STANDIN_2K, "hutong4k": HUTONG_4K}
STEPS = 64000  # P5.1: at 2048 each texel is seen 4x less often per step, so train twice as long
os.makedirs("results/decoded", exist_ok=True)
mat_key = sys.argv[1]
mat = MATERIALS[mat_key]
for what in sys.argv[2:]:
    what, _, only = what.partition(":")
    for ch in [int(only)] if only else [5, 8, 12]:
        keep = {"save_decoded": "results/decoded/%s_%s_c%d.npy" % (mat_key, what, ch)} if ch == 8 else {}
        if what in ("quality", "mobile"):
            decoder = QUALITY if what == "quality" else MOBILE
            run_one(cfg("p5_A%s_%s_c%d" % (what, mat_key, ch), [grid(2, ch, 2, concat=True)],
                        **{**MODEL, **KW, **TRAIN, **decoder, **mat, **keep, "steps": STEPS}))
        else:
            tex = {5: 1, 8: 2, 12: 3}[ch]
            run_b({"name": "p5_B_%s_t%d" % (mat_key, tex), "grids": [grid(2, 4 * tex, 8)], "hidden": [16, 16], "act": "hardgelu",
                   "noise": True, **TRAIN, **mat, **keep, "steps": STEPS, "bl_block": 4, "bl_planes": 2, "bl_weight_bits": 2},
                  ["4x4"], finetune_steps=4000, workdir="runs_cache/codec_b_p5_%s_t%d" % (mat_key, tex))
