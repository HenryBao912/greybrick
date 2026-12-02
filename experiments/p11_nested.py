"""P11: nested decoder. One file, decoded with the whole 64,64 MLP or with its first 16 units per layer.

Usage: p11_nested.py pilot            hutong and stand-in at 1024, widths 64 and 16
       p11_nested.py 2k MATERIAL...   hutong | standin | an ambientCG folder name such as acg_tiles101
Env:   SEED (default 0), WIDTHS (default "16", e.g. "16,32"),
       SLIM_WEIGHT (weight of the slice's error, default 1), TRI=1 (progressive layout, see ntc/slim.py)
Each trained model is logged once per width: same file, same bpp, different decode cost.
"""
import os
import sys

from best import HUTONG_2K, KW, LAZY, MODEL, QUALITY, STANDIN_2K, TRAIN
from common import cfg, grid

from ntc.run import build_and_train, score
from ntc.slim import slim_madds, tri_madds

G = [grid(2, 8, 2, concat=True)]
SEED = int(os.environ.get("SEED", "0"))
WIDTHS = [int(w) for w in os.environ.get("WIDTHS", "16").split(",")]
WEIGHT, TRI = float(os.environ.get("SLIM_WEIGHT", "1")), os.environ.get("TRI") == "1"
base = {**MODEL, **KW, **TRAIN, **LAZY, **QUALITY, "slim": WIDTHS, "slim_weight": WEIGHT, "slim_tri": TRI, "seed": SEED}
tail = ("" if WIDTHS == [16] else "_w" + "_".join(map(str, WIDTHS))) + ("" if WEIGHT == 1 else "_lw%g" % WEIGHT) + (
    "_tri" if TRI else "") + ("_seed%d" % SEED if SEED else "")


def material(tag):
    if tag == "hutong":
        return HUTONG_2K
    if tag == "standin":
        return STANDIN_2K
    return {"material": "textures/%s/material.json" % tag, "size": None}


def run(name, extra):
    model, ref, seconds, c = build_and_train(cfg(name, G, **{**base, **extra}))
    full = {"decode_width": 64, **({"mlp_madds": tri_madds(model.mlp, WIDTHS[0])} if TRI else {})}
    score(model, ref, c, seconds, extra=full)
    for w in WIDTHS:
        model.slim_width = w  # decode the same stored model with the nested small decoder
        score(model, ref, {**c, "name": "%s_decode%d" % (name, w)}, seconds,
              extra={"decode_width": w, "mlp_madds": slim_madds(model.mlp, w)})
        model.slim_width = None


if sys.argv[1] == "pilot":
    for tag, mat in [("hutong", {"material": "textures/hutong_wall/material.json", "size": 1024}),
                     ("standin", {"material": "textures/standin_bricks/material.json", "size": 1024})]:
        run("p11_nested_%s%s" % (tag, tail), mat)
else:
    for tag in sys.argv[2:]:
        run("p11_nested_%s2k%s" % (tag, tail), {**material(tag), "steps": 64000})
