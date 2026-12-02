"""Phase 2 item 6: training length, schedule and the two learning rates."""
from best import GRIDS, KW, MODEL
from common import cfg, run_configs

c = lambda name, **kw: cfg("p2_6_" + name, GRIDS, **{**MODEL, **KW, **kw})  # noqa: E731
run_configs([
    c("steps2000", steps=2000), c("steps4000", steps=4000), c("steps8000", steps=8000),
    c("steps16000", steps=16000), c("steps32000", steps=32000),
    c("constant_lr", schedule="constant"),
    c("lr_grid0.03", lr_grid=0.03), c("lr_grid0.003", lr_grid=0.003),
    c("lr_mlp0.015", lr_mlp=0.015), c("lr_mlp0.0015", lr_mlp=0.0015),
    c("batch16k_x4steps", batch=16384, steps=32000), c("batch262k_quarter_steps", batch=262144, steps=2000),
])
