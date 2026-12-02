"""Does compressing the maps TOGETHER save bits? (The central claim of neural material compression.)

Train three separate codecs (color only, normal only, roughness + AO only) at several rates,
using the same design and recipe as the joint codec r0109 (1/2 grid, 2-bit, concat, MLP 2x64 ReLU).
A map is switched off by giving it loss weight 0, so no new code path is needed (the unused MLP
outputs are still counted in the bits, which slightly favours the joint codec; the report also
gives latent bits alone).
scripts/crossmap_report.py then asks: how many bits do the separate codecs need IN TOTAL to
match the joint codec's quality on every map?
Usage: p6_crossmap.py [standin] [color] [normal] [packed]
"standin" repeats the test on the control material at 1024 (run names p6s_...), and trains the
joint codec too, because no joint run at 1024 exists for it.
"""
import sys

from best import KW, MODEL, TRAIN
from common import cfg, grid, run_configs

ONLY = {
    "color": {"color": 1, "normal": 0, "roughness": 0, "ao": 0},
    "normal": {"color": 0, "normal": 1, "roughness": 0, "ao": 0},
    "packed": {"color": 0, "normal": 0, "roughness": 1, "ao": 1},
}
CHANNELS = {"color": (1, 2, 3, 4, 6), "normal": (2, 3, 4, 6, 8), "packed": (1, 2, 3, 4)}
standin = "standin" in sys.argv[1:]
which = [a for a in sys.argv[1:] if a in ONLY] or list(ONLY)
prefix, mat = "p6", {}
if standin:
    # P7: this material's color and roughness share little with the other maps, so the separate
    # codecs need more channels to reach the joint codec's quality. Widen the range.
    CHANNELS = {"color": (2, 3, 4, 6, 8), "normal": (2, 3, 4, 6, 8), "packed": (1, 2, 3, 4, 6)}
    prefix, mat = "p6s", {"material": "textures/standin_bricks/material.json", "size": 1024}
configs = [cfg("%s_only_%s_d2c%db2" % (prefix, m, c), [grid(2, c, 2, concat=True)], map_weights=ONLY[m],
               **MODEL, **KW, **TRAIN, **mat) for m in which for c in CHANNELS[m]]
if standin:
    configs.insert(0, cfg("p6s_joint_d2c8b2", [grid(2, 8, 2, concat=True)], **MODEL, **KW, **TRAIN, **mat))
run_configs(configs)
