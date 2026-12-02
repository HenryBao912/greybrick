"""P10.3: codec A with a full mip chain against ASTC with a full mip chain.

Usage: p10_3_mips.py astc MATERIAL RUN_ID [RUN_ID ...]   ASTC chain with the block sizes of those mip-0 runs
       p10_3_mips.py astc_auto MATERIAL OUR_RUN_NAME      ASTC chains for the rows the tables need: equal chain
                                                          memory, the best mip-0 row with at most 4.2 bpp, and the
                                                          cheapest mip-0 row that reaches our level-0 PSNR
       p10_3_mips.py ours MATERIAL CH[:STEPS[:DECAY[:separate|lb4[:mobile]]]] ...
                                                          lb4 = 4-bit latents on the small grids, mobile = MLP 16,16
  MATERIAL: hutong1k | standin1k | hutong2k | standin2k | one of the six ambientCG names (2048)
"""
import json
import os
import sys

from best import HUTONG_2K, MOBILE, QUALITY, STANDIN_2K

sys.path.insert(0, ".")
from ntc.mip_run import run_astc_chain, run_mip  # noqa: E402

MATERIALS = {
    "hutong1k": {"material": "textures/hutong_wall/material.json", "size": 1024},
    "standin1k": {"material": "textures/standin_bricks/material.json", "size": 1024},
    "hutong2k": HUTONG_2K, "standin2k": STANDIN_2K,
}
for extra in ["woodfloor051", "rock035", "ground054", "tiles101", "bark012", "fabric061"]:
    MATERIALS[extra] = {"material": "textures/acg_%s/material.json" % extra, "size": None}
what, key = sys.argv[1], sys.argv[2]
mat = MATERIALS[key]
if what.startswith("astc"):
    runs = {r["run_id"]: r for r in map(json.loads, open("results/runs.jsonl"))}
    ids = sys.argv[3:]
    if what == "astc_auto":
        ours = [r for r in runs.values() if r["name"] == sys.argv[3]][-1]
        flat = [r for r in runs.values() if r["method"] == "astc" and r["material"] == ours["material"]
                and r["resolution"] == ours["resolution"] and r["mip"] == "0 only"]
        # A chain costs ASTC 4/3 of mip 0, so "equal chain memory" means a mip-0 row of about 3/4 of our chain bpp.
        # The limit gives ASTC up to 1% more chain bits than we use (4.6 against 4.57 at 8 channels).
        # If ASTC has no row that small (its floor is 12x12 blocks on all three textures), its cheapest row is used.
        within = [r for r in flat if r["bpp"] <= ours["bpp"] * 1.01 * 0.75]
        same_chain = max(within, key=lambda r: r["psnr_all"]) if within else min(flat, key=lambda r: r["bpp"])
        same_bits = max((r for r in flat if r["bpp"] <= 4.2), key=lambda r: r["psnr_all"])
        enough = min((r for r in flat if r["psnr_all"] >= ours["psnr_all"]), key=lambda r: r["bpp"])
        done = [r["config"]["blocks"] for r in runs.values() if r["method"] == "astc" and r["material"] == ours["material"]
                and r["resolution"] == ours["resolution"] and r["mip"].startswith("full chain")]
        ids = []
        for r in (same_chain, same_bits, enough):  # skip chains that already exist
            if r["config"]["blocks"] not in done and r["run_id"] not in ids:
                ids.append(r["run_id"])
    for run_id in ids:
        b = runs[run_id]["config"]["blocks"]
        run_astc_chain(mat["material"], mat["size"], b, "p10_3_astc_chain_%s_c%s_n%s_p%s" % (key, b["color"], b["normal"], b["packed"]))
else:
    for spec in sys.argv[3:]:
        parts = spec.split(":")
        ch = int(parts[0])
        steps = int(parts[1]) if len(parts) > 1 else (48000 if key.endswith("1k") else 96000)
        decay = float(parts[2]) if len(parts) > 2 else 2.0
        opt = parts[3] if len(parts) > 3 else ""
        share = opt != "separate"
        small = len(parts) > 4 and parts[4] == "mobile"
        seed = int(os.environ.get("SEED", "0"))  # SEED=1 in the environment reruns with another seed
        tail = ("_" + opt if opt else "") + ("_mobile" if small else "") + ("_seed%d" % seed if seed else "")
        run_mip({"name": "p10_3_mip_%s_c%d_s%dk_d%g%s" % (key, ch, steps // 1000, decay, tail),
                 "low_bits": 4 if opt == "lb4" else None,
                 "ch": ch, "bits": 2, "batch": 16384, "steps": steps, "lr_grid": 0.06, "lr_mlp": 0.005,
                 "mip_decay": decay, "mip_share": share, "seed": seed, **(MOBILE if small else QUALITY), **mat})
