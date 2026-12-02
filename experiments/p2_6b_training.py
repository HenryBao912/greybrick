"""Phase 2 item 6, follow-up on the new base: P2.6 showed smaller batches and a larger grid
learning rate train better for the same compute. Combine them and push each one step further.
"""
from best import GRIDS, KW, MODEL
from common import cfg, run_configs

c = lambda name, **kw: cfg("p2_6b_" + name, GRIDS, **{**MODEL, **KW, **kw})  # noqa: E731
run_configs([
    c("b16k_s32k", batch=16384, steps=32000),
    c("b16k_s32k_lrg0.03", batch=16384, steps=32000, lr_grid=0.03),
    c("b16k_s32k_lrg0.1", batch=16384, steps=32000, lr_grid=0.1),
    c("b4k_s128k_lrg0.03", batch=4096, steps=128000, lr_grid=0.03),
    c("b16k_s64k_lrg0.03", batch=16384, steps=64000, lr_grid=0.03),
    c("b16k_s32k_lrg0.03_lrm0.002", batch=16384, steps=32000, lr_grid=0.03, lr_mlp=0.002),
])
