"""Hypothesis: the size of codec A's win over ASTC follows how much a material's maps repeat each other.

Six more CC0 materials from ambientCG at 2048, picked by name before any result was seen
(wood floor, rock, ground, tiles, bark, fabric). The recipe is frozen: nothing is tuned here.
Usage: p9_more_materials.py astc     ASTC frontier for each material (CPU, safe beside training)
       p9_more_materials.py ours     codec A, MLP 64,64, 8 channels (about 4 bpp), 64,000 steps
       p9_more_materials.py mobile   the same with MLP 16,16
       p9_more_materials.py ours 5   codec A, MLP 64,64 at another channel count (5 = about 2.5 bpp)
The order is fixed, so if time runs out the missing ones are the last in the list, not the worst ones.
"""
import sys

from best import KW, MOBILE, MODEL, QUALITY, TRAIN
from common import cfg, grid

sys.path.insert(0, ".")
from ntc.baseline import UNIFORM, run_astc  # noqa: E402
from ntc.frontier import run_frontier  # noqa: E402
from ntc.run import run_one  # noqa: E402

NAMES = ["woodfloor051", "rock035", "ground054", "tiles101", "bark012", "fabric061"]
what = sys.argv[1]
ch = int(sys.argv[2]) if len(sys.argv) > 2 else 8
for name in NAMES:
    manifest = "textures/acg_%s/material.json" % name
    if what == "astc":
        for b in UNIFORM:  # the frontier is predicted from these six same-block encodes, so they come first
            run_astc(manifest, None, {"color": b, "normal": b, "packed": b}, "astc_" + b)
        run_frontier(manifest, None, max_bpp=9.5)
    else:
        decoder = QUALITY if what == "ours" else MOBILE
        run_one(cfg("p9_A%s_%s_c%d" % ("quality" if what == "ours" else "mobile", name, ch), [grid(2, ch, 2, concat=True)],
                    **{**MODEL, **KW, **TRAIN, **decoder, "material": manifest, "size": None, "steps": 64000}))
