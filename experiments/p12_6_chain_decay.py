"""P12.6: the headline chain recipe (one 64,64 decoder, 8 channels, 4-bit small grids) with mip_decay 4 or 2, saved to files.

Usage: p12_6_chain_decay.py DECAY MATERIAL...    MATERIAL as in p10_3_mips.py (hutong2k, standin2k, tiles101, ...)
Decay 4 samples every texel of the chain equally often (the recipe of P10.3b). Decay 2 gives far levels more queries.
Files go to out/p12_6_chain_<material>_d<decay>/ for the plane renders.
Env: SEED (default 0). Other seeds add _seed<N> to the name (P13.2).
     STEPS (default 96000). Another step count adds _s<N>k to the name (P13.8: does longer training pay?).
     CH (default 8 latent channels). Another count adds _c<N> to the name (P14.2: other bitrates).
"""
import os
import sys

from best import HUTONG_2K, QUALITY, STANDIN_2K

sys.path.insert(0, ".")
from ntc.mip_run import run_mip  # noqa: E402

MATERIALS = {"hutong2k": HUTONG_2K, "standin2k": STANDIN_2K}
for extra in ["woodfloor051", "rock035", "ground054", "tiles101", "bark012", "fabric061"]:
    MATERIALS[extra] = {"material": "textures/acg_%s/material.json" % extra, "size": None}
decay, seed, steps = float(sys.argv[1]), int(os.environ.get("SEED", "0")), int(os.environ.get("STEPS", "96000"))
ch = int(os.environ.get("CH", "8"))
for key in sys.argv[2:]:
    name = "p12_6_chain_%s_d%g%s%s" % (key, decay, "_seed%d" % seed if seed else "", "" if steps == 96000 else "_s%dk" % (steps // 1000)) + ("" if ch == 8 else "_c%d" % ch)
    run_mip({"name": name, "ch": ch, "bits": 2, "low_bits": 4, "batch": 16384, "steps": steps, "lr_grid": 0.06, "lr_mlp": 0.005,
             "mip_decay": decay, "seed": seed, "save_folder": "out/" + name, **QUALITY, **MATERIALS[key]})
