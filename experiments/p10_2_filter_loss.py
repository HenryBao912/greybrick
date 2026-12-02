"""P10.2: train for filtered lookups. Adds a loss on the average error of 2x2 texel blocks.

Usage: p10_2_filter_loss.py sweep [WEIGHT ...] | confirm2k WEIGHT
"""
import sys

from best import HUTONG_2K, KW, MODEL, QUALITY, STANDIN_2K, TRAIN
from common import cfg, grid, run_configs

G = [grid(2, 8, 2, concat=True)]
from best import LAZY  # P10.1
base = {**MODEL, **KW, **TRAIN, **QUALITY, **LAZY}
H1K = {"material": "textures/hutong_wall/material.json", "size": 1024}
S1K = {"material": "textures/standin_bricks/material.json", "size": 1024}
weights = [float(v) for v in sys.argv[2:]]
if sys.argv[1] == "sweep":
    runs = [cfg("p10_2_%s_w%g" % (tag, w), G, **{**base, **mat, "filter_loss": w})
            for w in (weights or [0, 1, 4, 16]) for tag, mat in [("hutong", H1K), ("standin", S1K)]]
else:
    runs = [cfg("p10_2_%s_w%g" % (tag, w), G, **{**base, **mat, "steps": 64000, "filter_loss": w})
            for w in weights for tag, mat in [("standin2k", STANDIN_2K), ("hutong2k", HUTONG_2K)]]
run_configs(runs)
