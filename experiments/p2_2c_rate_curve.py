"""Phase 2 item 2, rate curve of the new base family (grid at 1/2 resolution, 2-bit latents).

Rate is changed by the channel count. Extra rows test 4-bit and full-resolution grids at high rates.
"""
from common import QAT, cfg, grid, run_configs

runs = [cfg("p2_2c_d2c%db2" % c, [grid(2, c, 2)], **QAT) for c in (2, 4, 6, 12, 16, 24)]
runs += [
    cfg("p2_2c_hi_d2c8b4", [grid(2, 8, 4)], **QAT),      # 8 bpp
    cfg("p2_2c_hi_d1c4b2", [grid(1, 4, 2)], **QAT),      # 8 bpp
    cfg("p2_2c_hi_d2c12b4", [grid(2, 12, 4)], **QAT),    # 12 bpp
    cfg("p2_2c_hi_d1c6b2", [grid(1, 6, 2)], **QAT),      # 12 bpp
    cfg("p2_2c_lo_d4c8b2", [grid(4, 8, 2)], **QAT),      # 1 bpp
    cfg("p2_2c_lo_d4c16b2", [grid(4, 16, 2)], **QAT),    # 2 bpp
]
run_configs(runs)
