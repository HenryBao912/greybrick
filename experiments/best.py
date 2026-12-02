"""The best design found so far. Later ablations start from this, so it is updated after each item.

Each constant records which experiment chose it.
"""
from common import grid

# P2.2: one grid at 1/2 resolution, 8 channels, 2 bits per latent (r0060).
# P2.4: the MLP gets the 4 neighbouring latent vectors instead of their bilinear blend (r0091: +2.0 dB over bilinear with the
# positional encoding, r0090; +2.9 dB over bilinear without it, r0088).
GRIDS = [grid(2, 8, 2, concat=True)]
# P2.2b: noise training is essential at 2 bits (r0073 29.66 dB against r0074 25.27 dB without it).
# The freeze-and-fine-tune ending showed no gain for codec A (r0096), so it is off.
KW = {"noise": True}
# P2.3: positional encoding on (r0090, +0.9 dB with bilinear; required by concat, r0093).
MODEL = {"posenc": True}
# P2.6 and P2.6b: small batches with more steps train better for the same compute (r0103, r0106),
# and the latents want a larger learning rate (r0099). About 75 s alone at 1024.
TRAIN = {"batch": 16384, "steps": 32000, "lr_grid": 0.03}
# P10.1: the row-wise optimizer (ntc/lazy_adam.py) gives the same quality at 2048 in 180 s instead of 458 s
# (r0755, r0756 against r0509). It wants twice the grid learning rate. Add **LAZY after **TRAIN to use it.
LAZY = {"lazy_grid": True, "lr_grid": 0.06}
# P2.7: hard GELU; two decoder sizes go forward. P4.1: FP16 weights cost 0.00 dB.
QUALITY = {"hidden": [64, 64], "act": "hardgelu", "weight_mode": "fp16"}
MOBILE = {"hidden": [16, 16], "act": "hardgelu", "weight_mode": "fp16"}
HUTONG_2K = {"material": "textures/hutong_wall/material.json", "size": None}
STANDIN_2K = {"material": "textures/standin_bricks/material.json", "size": None}
HUTONG_4K = {"material": "textures/hutong_wall_4k/material.json", "size": None}
