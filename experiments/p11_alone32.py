"""P11.4 reference: a 32,32 decoder trained alone (its own latents), 1024, hutong and stand-in. Row-wise optimizer."""
from best import KW, LAZY, MODEL, QUALITY, TRAIN
from common import cfg, grid, run_configs

G = [grid(2, 8, 2, concat=True)]
base = {**MODEL, **KW, **TRAIN, **LAZY, **QUALITY, "hidden": [32, 32]}
run_configs([cfg("p11_alone32_%s" % tag, G, **{**base, "material": "textures/%s/material.json" % folder, "size": 1024})
             for tag, folder in [("hutong", "hutong_wall"), ("standin", "standin_bricks")]])
