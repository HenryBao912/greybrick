"""P10.1: does the row-wise optimizer (ntc/lazy_adam.py) match plain Adam, and at which learning rate?

Usage: p10_1_lazy_adam.py sweep | standin | confirm2k [LR ...]
       p10_1_lazy_adam.py 4k STEPS     the 4K hutong row again, now that a step costs the same at any size
       p10_1_lazy_adam.py mobile       plain against row-wise Adam for the 16,16 decoder, two materials at 1024
"""
import os
import sys

from best import HUTONG_2K, HUTONG_4K, KW, LAZY, MOBILE, MODEL, QUALITY, STANDIN_2K, TRAIN
from common import cfg, grid, run_configs

G = [grid(2, 8, 2, concat=True)]
base = {**MODEL, **KW, **TRAIN, **QUALITY}
S1K = {"material": "textures/standin_bricks/material.json", "size": 1024}
LRS = [float(v) for v in sys.argv[2:]] if sys.argv[1] not in ("4k", "mobile") else []
LRS = LRS or [0.03, 0.06, 0.12]
if sys.argv[1] == "mobile":  # P10.8: the same comparison for the small decoder, which the preset now also trains this way
    H1K = {"material": "textures/hutong_wall/material.json", "size": 1024}
    seed = int(os.environ.get("SEED", "0"))
    tail = "_seed%d" % seed if seed else ""
    if len(sys.argv) > 2 and sys.argv[2] == "2k":  # row-wise only, the two weak materials at 2048 (plain: r0471, r0609)
        wood = {"material": "textures/acg_woodfloor051/material.json", "size": None}
        runs = [cfg("p10_8_mobile_%s_rowwise" % tag, G, **{**base, **MOBILE, **mat, **LAZY, "steps": 64000})
                for tag, mat in [("standin2k", STANDIN_2K), ("woodfloor2k", wood)]]
    else:
        runs = [cfg("p10_8_mobile_%s_%s%s" % (tag, kind, tail), G, **{**base, **MOBILE, **mat, **extra, "seed": seed})
                for tag, mat in [("hutong", H1K), ("standin", S1K)][1 if seed else 0:]
                for kind, extra in [("plain", {}), ("rowwise", LAZY)]]
elif sys.argv[1] == "4k":
    steps = int(sys.argv[2])
    runs = [cfg("p10_1_hutong4k_lazy_s%dk" % (steps // 1000), G, **{**base, **HUTONG_4K, **LAZY, "steps": steps})]
elif sys.argv[1] == "sweep":
    runs = [cfg("p10_1_dense", G, **base)]
    runs += [cfg("p10_1_lazy_lr%g" % lr, G, **{**base, "lazy_grid": True, "lr_grid": lr}) for lr in LRS]
elif sys.argv[1] == "standin":
    runs = [cfg("p10_1_standin_lazy_lr%g" % lr, G, **{**base, **S1K, "lazy_grid": True, "lr_grid": lr}) for lr in LRS]
else:
    runs = [cfg("p10_1_%s_lazy_lr%g" % (tag, lr), G, **{**base, **mat, "steps": 64000, "lazy_grid": True, "lr_grid": lr})
            for lr in LRS for tag, mat in [("hutong2k", HUTONG_2K), ("standin2k", STANDIN_2K)]]
run_configs(runs)
