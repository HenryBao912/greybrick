"""Phase 2 item 1: two grids (high-res + low-res) vs one, at equal latent bits (4.0 bpp of latents).

Hypothesis: a coarse grid holds the slowly varying part (brick color, large shapes) cheaply,
so the fine grid can spend its channels on detail.
"""
from common import cfg, grid, run_configs

run_configs([
    cfg("p2_1_one_d4c8", [grid(4, 8, 8)]),
    cfg("p2_1_two_d4c6_d8c8", [grid(4, 6, 8), grid(8, 8, 8)]),
    cfg("p2_1_two_d4c4_d8c16", [grid(4, 4, 8), grid(8, 16, 8)]),
    cfg("p2_1_two_d4c7_d16c16", [grid(4, 7, 8), grid(16, 16, 8)]),
    cfg("p2_1_three_d4c6_d8c6_d16c8", [grid(4, 6, 8), grid(8, 6, 8), grid(16, 8, 8)]),
])
