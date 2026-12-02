"""Phase 2 item 2, follow-up: item 2 showed a finer grid with 2-bit latents wins (1/2 res, 8 ch, 2 bit).

Push the same idea: 1-bit latents, full resolution, a 1/3 grid, and two grids again on the new base.
All about 4.0 bpp of latents, all with noise + freeze-and-fine-tune unless the name says otherwise.
"""
from common import QAT, cfg, grid, run_configs

run_configs([
    cfg("p2_2b_d2c16b1", [grid(2, 16, 1)], **QAT),
    cfg("p2_2b_d1c4b1", [grid(1, 4, 1)], **QAT),
    cfg("p2_2b_d3c18b2", [grid(3, 18, 2)], **QAT),
    cfg("p2_2b_d3c9b4", [grid(3, 9, 4)], **QAT),
    cfg("p2_2b_d2c8b2_noise_only", [grid(2, 8, 2)], noise=True),
    cfg("p2_2b_d2c8b2_finetune_only", [grid(2, 8, 2)], finetune_frac=0.05),
    cfg("p2_2b_two_d2c6b2_d4c8b2", [grid(2, 6, 2), grid(4, 8, 2)], **QAT),
    cfg("p2_2b_two_d2c6b2_d4c4b4", [grid(2, 6, 2), grid(4, 4, 4)], **QAT),
    cfg("p2_2b_two_d2c4b2_d4c16b2", [grid(2, 4, 2), grid(4, 16, 2)], **QAT),
    cfg("p2_2b_two_d2c6b2_d8c8b8", [grid(2, 6, 2), grid(8, 8, 8)], **QAT),
])
