"""P11.6: the full mip chain with two decoders (64,64 and 16,16) on the same latents.

Usage: p11_6_chain.py MATERIAL...   hutong2k | standin2k | one of the six ambientCG names (2048), or hutong1k | standin1k
Env:   AUX_WEIGHT (default 0.3), SEED (default 0), STEPS (default 96000; 48000 at 1024),
       AUX (cheap decoder sizes, default "16,16"), OUT=1 (also write the files to out/<run name>),
       POLICY=1 (P11.9: big decoder weighted 1 on level 0 and 0.3 elsewhere, cheap decoder 0.3 on level 0 and 1 elsewhere)
Same recipe as the chain table of P10.3b (8 channels, 2-bit first grid, 4-bit small grids, every texel sampled
equally often), plus the cheap decoder. One row per material: "mips" = big decoder, "mips_small" = cheap decoder.
"""
import os
import sys

from best import HUTONG_2K, QUALITY, STANDIN_2K

sys.path.insert(0, ".")
from ntc.mip_run import run_mip  # noqa: E402

MATERIALS = {
    "hutong1k": {"material": "textures/hutong_wall/material.json", "size": 1024},
    "standin1k": {"material": "textures/standin_bricks/material.json", "size": 1024},
    "hutong2k": HUTONG_2K, "standin2k": STANDIN_2K,
}
for extra in ["woodfloor051", "rock035", "ground054", "tiles101", "bark012", "fabric061"]:
    MATERIALS[extra] = {"material": "textures/acg_%s/material.json" % extra, "size": None}
WEIGHT, SEED = float(os.environ.get("AUX_WEIGHT", "0.3")), int(os.environ.get("SEED", "0"))
AUX = [int(v) for v in os.environ.get("AUX", "16,16").split(",")]
POLICY = {"level_weights": {"big": [1.0, 0.3], "aux": [0.3, 1.0]}} if os.environ.get("POLICY") == "1" else {}
# P12.2: AUX_FAR=1 raises only the cheap decoder's weight on levels 1 and up; DECAY sets how often far levels are sampled.
FAR = {"level_weights": {"big": [1.0, 1.0], "aux": [0.3, 1.0]}} if os.environ.get("AUX_FAR") == "1" else {}
DECAY = float(os.environ.get("DECAY", "4"))
for key in sys.argv[1:]:
    steps = int(os.environ.get("STEPS", "48000" if key.endswith("1k") else "96000"))
    name = "p11_6_chain_%s_%s%s%s%s" % (key, "policy" if POLICY else "far" if FAR else "lw%g" % WEIGHT,
                                        "" if AUX == [16, 16] else "_a%d" % AUX[0], "" if DECAY == 4 else "_d%g" % DECAY,
                                        "_seed%d" % SEED if SEED else "")
    save = {"save_folder": "out/" + name} if os.environ.get("OUT") == "1" else {}
    run_mip({"name": name, "ch": 8, "bits": 2, "low_bits": 4, "batch": 16384, "steps": steps, "lr_grid": 0.06, "lr_mlp": 0.005,
             "mip_decay": DECAY, "aux_hidden": AUX, "aux_weight": WEIGHT, "seed": SEED, **POLICY, **FAR, **save, **QUALITY, **MATERIALS[key]})
