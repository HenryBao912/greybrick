"""P9 follow-up: extend the ASTC frontier of the six extra materials from 9.5 to 24 bpp.

Needed for the equal-quality reading: on some materials ASTC does not reach codec A's 4 bpp quality
below 9.5 bpp, and the comparison must use a real frontier point, not a same-block encode.
"""
import sys

sys.path.insert(0, ".")
from ntc.frontier import run_frontier  # noqa: E402

for name in ["woodfloor051", "rock035", "ground054", "tiles101", "bark012", "fabric061"]:
    run_frontier("textures/acg_%s/material.json" % name, None, max_bpp=24.0)
