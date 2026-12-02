"""ASTC under 4-tap filtering at 2048, at the three matched rates, for both materials.

The 2048 ASTC rows were logged before the filtered metric existed, so the same encodes are run again.
ASTC's hardware bilinear filter is exactly "decode 4 texels, blend", which is the 4-tap number.
"""
import sys

sys.path.insert(0, ".")
from ntc.baseline import run_astc  # noqa: E402

MIXES = [("12x12", "12x12", "12x12"), ("10x10", "8x8", "12x12"), ("10x10", "6x6", "10x10")]
for manifest in ("textures/hutong_wall/material.json", "textures/standin_bricks/material.json"):
    for c, n, p in MIXES:
        run_astc(manifest, 2048, {"color": c, "normal": n, "packed": p}, "astc_filtered_ref_c%s_n%s_p%s" % (c, n, p))
