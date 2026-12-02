"""P11.3 onward: two separate MLPs (64,64 and a small one) on the same latents. One file, two decode costs.

Usage: p11_two_decoders.py pilot            hutong and stand-in at 1024
       p11_two_decoders.py 2k MATERIAL...   hutong | standin | an ambientCG folder name such as acg_tiles101
Env:   SEED (default 0), AUX_WEIGHT (default 1), DETACH=1 (the small decoder's error does not reach the latents),
       AUX (hidden sizes of the small decoder, default "16,16"), STEPS (2k mode, default 64000),
       CH (latent channels, default 8),
       ALONE=1 (2k mode: the plain one-decoder 64,64 codec with the same recipe, as a reference at another step count)
Each trained model is logged twice: decoded with the big MLP and with the small one. Both rows carry the
size of the whole file, which holds both MLPs.
"""
import os
import sys

from best import HUTONG_2K, KW, LAZY, MODEL, QUALITY, STANDIN_2K, TRAIN
from common import cfg, grid

from ntc import metrics, quant
from ntc.run import build_and_train, score

CH = int(os.environ.get("CH", "8"))
G = [grid(2, CH, 2, concat=True)]
SEED, WEIGHT = int(os.environ.get("SEED", "0")), float(os.environ.get("AUX_WEIGHT", "1"))
DETACH = os.environ.get("DETACH") == "1"
AUX = [int(v) for v in os.environ.get("AUX", "16,16").split(",")]
base = {**MODEL, **KW, **TRAIN, **LAZY, **QUALITY, "aux_hidden": AUX, "aux_weight": WEIGHT, "aux_detach": DETACH, "seed": SEED}
tail = ("" if AUX == [16, 16] else "_a" + "_".join(map(str, AUX))) + ("_detach" if DETACH else "") + (
    "" if WEIGHT == 1 else "_lw%g" % WEIGHT) + ("" if CH == 8 else "_c%d" % CH) + ("_seed%d" % SEED if SEED else "")


def material(tag):
    if tag == "hutong":
        return HUTONG_2K
    if tag == "standin":
        return STANDIN_2K
    return {"material": "textures/%s/material.json" % tag, "size": None}


def run(name, extra):
    model, ref, seconds, c = build_and_train(cfg(name, G, **{**base, **extra}))
    quant.quantize_mlp_(model.aux, c["weight_mode"])
    h, w, _ = ref.shape
    # The file holds the latents and BOTH MLPs, whichever decoder is used.
    bits = model.latent_bits() + quant.mlp_bits(model.mlp, c["weight_mode"]) + quant.mlp_bits(model.aux, c["weight_mode"])
    size = {"bits": bits, "bytes": bits / 8, "bpp": metrics.bpp(bits, h, w), "aux_bits": quant.mlp_bits(model.aux, c["weight_mode"])}
    score(model, ref, c, seconds, extra={"decoder": "big", **size})
    model.use_aux = True
    score(model, ref, {**c, "name": name + "_small"}, seconds, extra={"decoder": "small", "mlp_madds": model.aux_madds(), **size})


if sys.argv[1] == "pilot":
    for tag, mat in [("hutong", {"material": "textures/hutong_wall/material.json", "size": 1024}),
                     ("standin", {"material": "textures/standin_bricks/material.json", "size": 1024})]:
        run("p11_two_%s%s" % (tag, tail), mat)
else:
    steps = int(os.environ.get("STEPS", "64000"))
    stail = "" if steps == 64000 else "_s%dk" % (steps // 1000)  # a distinct name, so the 64,000-step tables are not touched
    for tag in sys.argv[2:]:
        if os.environ.get("ALONE") == "1":
            from ntc.run import run_one
            one = {k: v for k, v in base.items() if not k.startswith("aux_")}
            hidden = [int(v) for v in os.environ.get("HIDDEN", "64,64").split(",")]  # HIDDEN=32,32: the mid-size decoder alone
            run_one(cfg("p11_alone%d_%s2k%s" % (hidden[0], tag, stail), G, **{**one, **material(tag), "steps": steps, "hidden": hidden}))
        else:
            run("p11_two_%s2k%s%s" % (tag, tail, stail), {**material(tag), "steps": steps})
