"""Phase 2 item 7: decoder cost for mobile. PSNR vs multiply-adds per texel at fixed bpp.

Same latents budget in every row (1/2 grid, 8 ch, 2 bit, about 4.2 bpp); only the MLP changes.
A phone cannot afford a large decoder, so this curve matters as much as the rate-distortion curve.
"""
from best import GRIDS, KW, MODEL, TRAIN
from common import cfg, run_configs

runs = []
for act in ("relu", "hardgelu"):
    for hidden in ([64, 64], [32, 32], [16, 16], [64], [32], [16], [8]):
        name = "p2_7_%s_%s" % (act, "x".join(str(h) for h in hidden))
        runs.append(cfg(name, GRIDS, **{**MODEL, **KW, **TRAIN, "hidden": hidden, "act": act}))
runs.append(cfg("p2_7_relu_128x128", GRIDS, **{**MODEL, **KW, **TRAIN, "hidden": [128, 128]}))
run_configs(runs)
