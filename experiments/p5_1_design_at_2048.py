"""Phase 5, step 1: does the design chosen at 1024 hold at the real size, 2048?

The sweeps ran on a 1024 downsample. At 2048 there are 4x the texels, so (a) the same number of
steps sees each texel 4x less often, and (b) detail per texel is lower, so a coarser grid might win.
All rows about 4.03 bpp, hutong wall 2048 (downsampled from an 8K source), quality decoder, FP16 weights.
"""
from best import HUTONG_2K, KW, MODEL, QUALITY, TRAIN
from common import cfg, grid, run_configs

base = {**MODEL, **KW, **TRAIN, **QUALITY, **HUTONG_2K}
g = lambda d, c, b: [grid(d, c, b, concat=True)]  # noqa: E731
run_configs([
    cfg("p5_1_d2c8b2_s32k", g(2, 8, 2), **base),
    cfg("p5_1_d2c8b2_s64k", g(2, 8, 2), **{**base, "steps": 64000}),
    cfg("p5_1_d2c8b2_s128k", g(2, 8, 2), **{**base, "steps": 128000}),
    cfg("p5_1_d4c32b2_s32k", g(4, 32, 2), **base),
    cfg("p5_1_d2c4b4_s32k", g(2, 4, 4), **base),
    cfg("p5_1_d3c18b2_s32k", g(3, 18, 2), **base),
    cfg("p5_1_d2c8b2_s64k_b64k", g(2, 8, 2), **{**base, "steps": 64000, "batch": 65536}),
])
