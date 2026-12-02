"""Phase 2 item 5: normal stored as XY with rebuilt Z vs XYZ, and per-map loss weights.

Hypotheses: (a) Z is redundant for unit normals, so predicting 2 channels frees capacity.
(b) Weighting a map more moves error away from it. This cannot raise the all-channel PSNR
(equal weights already minimise that), so it is a tool for moving quality between maps.
Then: the rate curve of the current best design, for the Phase 2 chart.
"""
from best import GRIDS, KW, MODEL, TRAIN
from common import cfg, grid, run_configs

w = lambda c, n, r, a: {"color": c, "normal": n, "roughness": r, "ao": a}  # noqa: E731
base = {**MODEL, **KW, **TRAIN}
runs = [
    cfg("p2_5_xyz", GRIDS, **base),
    cfg("p2_5_xy", GRIDS, normal_xy=True, **base),
    cfg("p2_5_w_normal2", GRIDS, map_weights=w(1, 2, 1, 1), **base),
    cfg("p2_5_w_color2", GRIDS, map_weights=w(2, 1, 1, 1), **base),
    cfg("p2_5_w_normal_half", GRIDS, map_weights=w(1, 0.5, 1, 1), **base),
]
g = lambda d, c, b: [grid(d, c, b, concat=True)]  # noqa: E731
runs += [cfg("p2_9_rate_d%sc%db%d" % (d, c, b), g(d, c, b), **base) for d, c, b in [
    (4, 8, 2), (4, 16, 2), (2, 2, 2), (2, 4, 2), (2, 6, 2), (2, 12, 2), (2, 16, 2), (2, 8, 4), (1, 4, 2), (2, 12, 4), (1, 6, 2)]]
run_configs(runs)
