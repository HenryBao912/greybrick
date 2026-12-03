"""P13.5: ASTC's full frontier with -exhaustive, and the headline rules applied to it. CPU only.

Usage: p13_5_exhaustive_frontier.py           all eight materials
Every texture (color, normal, packed) of every material is encoded with -exhaustive at the six block sizes on mip
levels 0 to 5. The three textures are independent, so for any mix of block sizes the bits add and the squared errors
add: all 216 mixes are computed exactly from 18 encodes per level. The published rules are then applied to them.
Writes results/figures/astc_exhaustive_frontier_table.md and results/astc_exhaustive_frontier_report.json.
Records use method "astc_exhaustive": no published table reads them.
MIXES_ONLY=1 in the environment: encode again, log nothing, and write every mix with its PSNR on levels 0 to 5 to
results/astc_exhaustive_mixes.json, so that other scripts (scripts/headline_report.py) can apply the rules without astcenc.
"""
import itertools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from ntc import metrics  # noqa: E402
from ntc.astc import roundtrip  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import get_material, log_run  # noqa: E402

BLOCKS, LEVELS, SIZE = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"], 6, 2048
KEYS = {"hutong": ("hutong_wall", "p5_A%s_hutong2k_c8", "hutong2k"), "acg_tiles101": ("acg_tiles101", "p9_A%s_tiles101_c8", "tiles101"),
        "acg_ground054": ("acg_ground054", "p9_A%s_ground054_c8", "ground054"),
        "acg_woodfloor051": ("acg_woodfloor051", "p9_A%s_woodfloor051_c8", "woodfloor051"),
        "acg_fabric061": ("acg_fabric061", "p9_A%s_fabric061_c8", "fabric061"), "acg_rock035": ("acg_rock035", "p9_A%s_rock035_c8", "rock035"),
        "acg_bark012": ("acg_bark012", "p9_A%s_bark012_c8", "bark012"), "standin": ("standin_bricks", "p5_A%s_standin2k_c8", "standin2k")}
runs = [json.loads(line) for line in open("results/runs.jsonl")]
last = lambda name: ([r for r in runs if r["name"] == name and r["resolution"] == SIZE] or [None])[-1]  # noqa: E731
psnr = lambda m: 10.0 * math.log10(1.0 / m)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def chain_bits(mix):
    """Bits of a full ASTC chain with these block sizes: 128 bits per block on every level, exact."""
    return sum(128 * math.ceil((SIZE >> k) / int(b.split("x")[0])) ** 2 for k in range(12) for b in mix)


def encode_all(material, mips):
    """enc[level][texture][block] = (bits, list of per-channel-group MSE). Packed holds roughness and AO."""
    enc = []
    for k in range(LEVELS):
        m = mips[k]
        packed = np.zeros(m.shape[:2] + (3,), np.uint8)
        packed[..., 0], packed[..., 1] = m[..., 7], m[..., 6]            # R = AO, G = roughness, as in ntc/astc.py
        work = "runs_cache/astc_exh_frontier_%s/level%d" % (material, k)
        level = {"color": {}, "normal": {}, "packed": {}}
        for b in BLOCKS:
            c, cb = roundtrip(m[..., 0:3], b, "srgb", work, "color", "-exhaustive")
            n, nb = roundtrip(m[..., 3:6], b, "normal", work, "normal", "-exhaustive")
            p, pb = roundtrip(packed, b, "linear", work, "packed", "-exhaustive")
            level["color"][b] = (cb, [metrics.mse(m[..., 0:3], c)])
            level["normal"][b] = (nb, [metrics.mse(m[..., 3:6], n)])
            level["packed"][b] = (pb, [metrics.mse(m[..., 6], p[..., 1]), metrics.mse(m[..., 7], p[..., 0])])
        enc.append(level)
    return enc


def mix_level(enc, k, mix):
    """(bits, all-channel PSNR) of a mix (color, normal, packed) on level k: 3 + 3 + 1 + 1 channels, equal weight."""
    c, n, p = (enc[k][t][b] for t, b in zip(("color", "normal", "packed"), mix))
    return c[0] + n[0] + p[0], psnr((3 * c[1][0] + 3 * n[1][0] + p[1][0] + p[1][1]) / 8.0)


out = ["# ASTC's full -exhaustive frontier, and the headline rules applied to it, 2048, eight materials", "",
       "The tables made before this one use astcenc -thorough. Here all 216 block-size mixes (the six square block sizes) are scored from -exhaustive encodes. The decay-2 columns are seed 0; the headline table has three seeds.",
       "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR. Our runs are the published ones.", "",
       "| material | mip 0 only: ASTC best with at most 4.2 bpp, thorough, exhaustive dB (mix) | our 64,64, 32,32 cheap, 16,16 over the exhaustive one | memory ratio, mip 0 only: thorough, exhaustive | chain, decay 4: level 0 over ASTC at equal chain memory: thorough, exhaustive | levels 0 to 5 above exhaustive ASTC: decay 4, decay 2 | memory ratio, full chain, decay 4: thorough, exhaustive | memory ratio, full chain, decay 2: thorough, exhaustive |",
       "|" + "---|" * 8]
slim = []
thorough_chain = {r["material"]: r for r in json.load(open("results/mip_report.json"))}
thorough_d2 = {r["material"]: r for r in json.load(open("results/chain_decay_report.json"))}
for key in sys.argv[1:] or list(KEYS):
    material, alone, ckey = KEYS[key]
    mips = build_mips(get_material("textures/%s/material.json" % material, None))
    enc = encode_all(material, mips)
    mixes = []
    for mix in itertools.product(BLOCKS, repeat=3):
        bits, p0 = mix_level(enc, 0, mix)
        assert sum(128 * math.ceil(SIZE / int(b.split("x")[0])) ** 2 for b in mix) == bits     # the bit count is exact
        mixes.append({"mix": mix, "bpp": bits / SIZE ** 2, "psnr": p0})
    if os.environ.get("MIXES_ONLY") == "1":
        dump = json.load(open("results/astc_exhaustive_mixes.json")) if os.path.exists("results/astc_exhaustive_mixes.json") else {}
        dump[material] = [{"mix": list(m["mix"]), "bpp": m["bpp"], "chain_bpp": chain_bits(m["mix"]) / SIZE ** 2,
                           "psnr": [mix_level(enc, k, m["mix"])[1] for k in range(LEVELS)]} for m in mixes]
        json.dump(dump, open("results/astc_exhaustive_mixes.json", "w"))
        print("mixes written for", material, flush=True)
        continue
    for b in BLOCKS:                                                    # the six same-block rows, logged for traceability
        bits, p0 = mix_level(enc, 0, (b, b, b))
        log_run({"method": "astc_exhaustive", "name": "p13_5_exh_%s_%s" % (material, b), "material": material, "resolution": SIZE,
                 "mip": "0 only", "device": "cpu (astcenc -exhaustive)", "bits": bits, "bpp": bits / SIZE ** 2, "psnr_all": p0,
                 "bits_per_texture": {t: enc[0][t][b][0] for t in enc[0]}, "mse_color": enc[0]["color"][b][1][0],
                 "mse_normal": enc[0]["normal"][b][1][0], "mse_roughness": enc[0]["packed"][b][1][0], "mse_ao": enc[0]["packed"][b][1][1]})
    flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == SIZE and r["mip"] == "0 only"]
    big, small16, small32 = last(alone % "quality"), last(alone % "mobile"), last("p11_two_%s2k_a32_32_lw0.3_small" % key)
    chains = {4: last("p10_3_mip_%s_c8_s96k_d4_lb4" % ckey), 2: last("p12_6_chain_%s_d2" % ckey)}
    same_t = max((r for r in flat if r["bpp"] <= 4.2), key=lambda r: r["psnr_all"])
    same_e = max((m for m in mixes if m["bpp"] <= 4.2), key=lambda m: m["psnr"])
    ratio0_t = min((r for r in flat if r["psnr_all"] >= big["psnr_all"]), key=lambda r: r["bpp"])["bpp"] / big["bpp"]
    ratio0_e = min((m for m in mixes if m["psnr"] >= big["psnr_all"]), key=lambda m: m["bpp"])["bpp"] / big["bpp"]
    row = {"material": material, "mip0_astc": [same_t["psnr_all"], same_e["psnr"]], "mip0_mix": list(same_e["mix"]),
           "gain_big": big["psnr_all"] - same_e["psnr"], "gain_32": small32["psnr_all"] - same_e["psnr"],
           "gain_16": small16["psnr_all"] - same_e["psnr"], "ratio_mip0": [ratio0_t, ratio0_e], "chain": {}}
    for decay, ours in chains.items():
        eq = max((m for m in mixes if m["bpp"] <= ours["bpp"] * 1.01 * 0.75), key=lambda m: m["psnr"])     # equal chain memory
        levels = [mix_level(enc, k, eq["mix"])[1] for k in range(LEVELS)]
        enough = min((m for m in mixes if m["psnr"] >= ours["psnr_all"]), key=lambda m: m["bpp"])           # equal level-0 quality
        rec = {"method": "astc_exhaustive", "name": "p13_5_mix_%s_equal_memory_d%d" % (material, decay), "material": material,
               "resolution": SIZE, "mip": "full chain; top-level metrics are level 0", "device": "cpu (astcenc -exhaustive)",
               "config": {"blocks": dict(zip(("color", "normal", "packed"), eq["mix"])), "quality": "-exhaustive"},
               "bpp": chain_bits(eq["mix"]) / SIZE ** 2, "psnr_all": levels[0], "mips": [{"level": k, "psnr_all": v} for k, v in enumerate(levels)],
               "note": "combined exactly from per-texture -exhaustive encodes (independent textures)"}
        row["chain"][decay] = {"run": log_run(rec), "ours_run": ours["run_id"], "gain0": ours["psnr_all"] - levels[0],
                               "levels_above": sum(o["psnr_all"] > a for o, a in zip(ours["mips"], levels)),
                               "worst_level_gain": min(o["psnr_all"] - a for o, a in zip(ours["mips"], levels)),
                               "ratio": chain_bits(enough["mix"]) / SIZE ** 2 / ours["bpp"], "equal_quality_mix": list(enough["mix"])}
    row["thorough"] = {"gain0_d4": thorough_chain[material]["gain_level0_db"], "ratio_d4": thorough_chain[material]["ratio_chain"],
                       "ratio_d2": thorough_d2[material]["d2"]["ratio"]}
    slim.append(row)
    c4, c2, t = row["chain"][4], row["chain"][2], row["thorough"]
    out.append("| %s | %.2f, %.2f (%s) | %+.2f, %+.2f, %+.2f | %.2fx, %.2fx | %+.2f, %+.2f | %d of 6, %d of 6 | %.2fx, %.2fx | %.2fx, %.2fx |" % (
        material, same_t["psnr_all"], same_e["psnr"], " ".join(same_e["mix"]), row["gain_big"], row["gain_32"], row["gain_16"],
        ratio0_t, ratio0_e, t["gain0_d4"], c4["gain0"], c4["levels_above"], c2["levels_above"], t["ratio_d4"], c4["ratio"], t["ratio_d2"], c2["ratio"]))
    print(out[-1], flush=True)
    json.dump(slim, open("results/astc_exhaustive_frontier_report.json", "w"), indent=1)
if os.environ.get("MIXES_ONLY") == "1":
    sys.exit(0)
rng = lambda v: "%.2fx to %.2fx, median %.2fx" % (min(v), max(v), med(v))  # noqa: E731
gr = lambda v: "%+.2f to %+.2f dB, median %+.2f" % (min(v), max(v), med(v))  # noqa: E731
out += ["", "Against -exhaustive ASTC, %d materials:" % len(slim),
        "- 64,64 decoder over ASTC at mip 0 (at most 4.2 bpp): %s." % gr([r["gain_big"] for r in slim]),
        "- 32,32 cheap decoder: %s. 16,16 decoder: %s." % (gr([r["gain_32"] for r in slim]), gr([r["gain_16"] for r in slim])),
        "- Memory ratio, mip 0 only: %s (thorough: %s)." % (rng([r["ratio_mip0"][1] for r in slim]), rng([r["ratio_mip0"][0] for r in slim])),
        "- Full chain, decay 4: level 0 over ASTC at equal chain memory %s; memory ratio %s (thorough: %s); levels above ASTC %d of %d." % (
            gr([r["chain"][4]["gain0"] for r in slim]), rng([r["chain"][4]["ratio"] for r in slim]), rng([r["thorough"]["ratio_d4"] for r in slim]),
            sum(r["chain"][4]["levels_above"] for r in slim), 6 * len(slim)),
        "- Full chain, decay 2: level 0 over ASTC at equal chain memory %s; memory ratio %s (thorough: %s); levels above ASTC %d of %d." % (
            gr([r["chain"][2]["gain0"] for r in slim]), rng([r["chain"][2]["ratio"] for r in slim]), rng([r["thorough"]["ratio_d2"] for r in slim]),
            sum(r["chain"][2]["levels_above"] for r in slim), 6 * len(slim))]
open("results/figures/astc_exhaustive_frontier_table.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[-7:]))
