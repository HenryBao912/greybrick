"""P13.1b: which headline claims move if ASTC is encoded with -exhaustive? CPU only.

Usage: p13_1b_exhaustive_claims.py              all eight materials
Writes results/figures/astc_exhaustive_table.md and results/astc_exhaustive_report.json. Records use method
"astc_exhaustive", so no existing table changes. Rules as in the published tables:
  mip 0 only, equal memory : ASTC's best mip-0 row with at most 4.2 bpp
  mip 0 only, equal quality: the cheapest mip-0 row whose PSNR reaches our 64,64 decoder (p5/p9 runs, 4.03 bpp)
  full chain, equal quality: the cheapest mip-0 row whose PSNR reaches level 0 of our chain (P10.3b runs), with its chain
A cheaper row is tried with -exhaustive when its -thorough PSNR is within 0.6 dB of ours.
"""
import json
import sys

sys.path.insert(0, ".")
from ntc import metrics  # noqa: E402
from ntc.astc import astc_material  # noqa: E402
from ntc.data import material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import get_material, log_run  # noqa: E402

KEYS = {"hutong": ("hutong_wall", "p5_A%s_hutong2k_c8", "hutong2k"), "acg_tiles101": ("acg_tiles101", "p9_A%s_tiles101_c8", "tiles101"),
        "acg_ground054": ("acg_ground054", "p9_A%s_ground054_c8", "ground054"),
        "acg_woodfloor051": ("acg_woodfloor051", "p9_A%s_woodfloor051_c8", "woodfloor051"),
        "acg_fabric061": ("acg_fabric061", "p9_A%s_fabric061_c8", "fabric061"), "acg_rock035": ("acg_rock035", "p9_A%s_rock035_c8", "rock035"),
        "acg_bark012": ("acg_bark012", "p9_A%s_bark012_c8", "bark012"), "standin": ("standin_bricks", "p5_A%s_standin2k_c8", "standin2k")}
runs = [json.loads(line) for line in open("results/runs.jsonl")]
last = lambda name: ([r for r in runs if r["name"] == name and r["resolution"] == 2048] or [None])[-1]  # noqa: E731
cache = {}


def exhaustive(row, mips, levels):
    """-exhaustive encode of this row's block sizes on the first `levels` mip levels. Returns (level-0 PSNR, bpp of those levels, run id)."""
    key = (row["run_id"], levels)
    if key not in cache:
        tag = material_tag(row["config"]["material"])
        decoded, bits = [], 0
        for k in range(levels):
            out, b, _ = astc_material(mips[k], row["config"]["blocks"], "runs_cache/astc_exhaustive_%s/level%d" % (tag, k), quality="-exhaustive")
            decoded.append(out)
            bits += b
        res = metrics.evaluate(mips[0], decoded[0])
        rec = {"method": "astc_exhaustive", "name": "p13_1b_%s_%s_levels%d" % (tag, "_".join(row["config"]["blocks"].values()), levels),
               "material": tag, "resolution": 2048, "mip": "0 only" if levels == 1 else "full chain; top-level metrics are level 0",
               "device": "cpu (astcenc -exhaustive)", "seed": None, "bits": bits, "bpp": metrics.bpp(bits, 2048, 2048),
               "thorough_run": row["run_id"], "thorough_psnr_all": row["psnr_all"], **res, "config": {**row["config"], "quality": "-exhaustive"}}
        cache[key] = (res["psnr_all"], rec["bpp"], log_run(rec))
    return cache[key]


def cheapest_reaching(flat, ours_psnr, mips):
    """The rule 'cheapest row that reaches our PSNR', with -thorough and with -exhaustive. Returns (thorough row, exhaustive row, its PSNR)."""
    thorough = min((r for r in flat if r["psnr_all"] >= ours_psnr), key=lambda r: r["bpp"])
    best = (thorough, exhaustive(thorough, mips, 1)[0])
    for r in sorted(flat, key=lambda r: r["bpp"]):
        if r["bpp"] < thorough["bpp"] and r["psnr_all"] >= ours_psnr - 0.6:
            p = exhaustive(r, mips, 1)[0]
            if p >= ours_psnr:
                best = (r, p)
                break
    return thorough, best[0], best[1]


out = ["# What changes if ASTC is encoded with -exhaustive, 2048, eight materials", "",
       "Every published table uses astcenc -thorough. This table re-encodes the rows the headline claims rest on with -exhaustive.",
       "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR.", "",
       "| material | mip 0 only, ASTC at most 4.2 bpp: thorough, exhaustive dB (runs) | our 64,64 over it: thorough, exhaustive | our 32,32 cheap decoder over it: thorough, exhaustive | our 16,16 over it: thorough, exhaustive | memory ratio, mip 0 only: thorough, exhaustive | memory ratio, full chain: thorough, exhaustive |",
       "|" + "---|" * 7]
slim = []
for key in sys.argv[1:] or list(KEYS):
    material, alone, chain_key = KEYS[key]
    mips = build_mips(get_material("textures/%s/material.json" % material, None))
    flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048 and r["mip"] == "0 only"]
    big, small16 = last(alone % "quality"), last(alone % "mobile")
    small32 = last("p11_two_%s2k_a32_32_lw0.3_small" % key)
    chain = last("p10_3_mip_%s_c8_s96k_d4_lb4" % chain_key)
    same = max((r for r in flat if r["bpp"] <= 4.2), key=lambda r: r["psnr_all"])
    same_ex = exhaustive(same, mips, 1)
    t0, e0, _ = cheapest_reaching(flat, big["psnr_all"], mips)
    tc, ec, _ = cheapest_reaching(flat, chain["psnr_all"], mips)
    chain_of = lambda row: [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048  # noqa: E731
                            and r["mip"].startswith("full chain") and r["config"]["blocks"] == row["config"]["blocks"]][-1]
    ratio_chain_t = chain_of(tc)["bpp"] / chain["bpp"]
    ratio_chain_e = exhaustive(ec, mips, len(mips))[1] / chain["bpp"]
    row = {"material": material, "astc_same_thorough": same["psnr_all"], "astc_same_exhaustive": same_ex[0],
           "astc_same_runs": [same["run_id"], same_ex[2]],
           "gain_big": [big["psnr_all"] - same["psnr_all"], big["psnr_all"] - same_ex[0]],
           "gain_32": [small32["psnr_all"] - same["psnr_all"], small32["psnr_all"] - same_ex[0]],
           "gain_16": [small16["psnr_all"] - same["psnr_all"], small16["psnr_all"] - same_ex[0]],
           "ratio_mip0": [t0["bpp"] / big["bpp"], e0["bpp"] / big["bpp"]], "ratio_chain": [ratio_chain_t, ratio_chain_e]}
    slim.append(row)
    out.append("| %s | %.2f, %.2f (%s, %s) | %+.2f, %+.2f | %+.2f, %+.2f | %+.2f, %+.2f | %.2fx, %.2fx | %.2fx, %.2fx |" % (
        material, same["psnr_all"], same_ex[0], same["run_id"], same_ex[2], *row["gain_big"], *row["gain_32"], *row["gain_16"],
        *row["ratio_mip0"], *row["ratio_chain"]))
    print(out[-1], flush=True)
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
for name, k in (("64,64 decoder over ASTC at mip 0", "gain_big"), ("32,32 cheap decoder over ASTC at mip 0", "gain_32"),
                ("16,16 decoder over ASTC at mip 0", "gain_16")):
    out += ["", "%s: thorough %+.2f to %+.2f dB, median %+.2f; exhaustive %+.2f to %+.2f dB, median %+.2f." % (
        name, min(r[k][0] for r in slim), max(r[k][0] for r in slim), med([r[k][0] for r in slim]),
        min(r[k][1] for r in slim), max(r[k][1] for r in slim), med([r[k][1] for r in slim]))]
for name, k in (("Memory ratio, mip 0 only", "ratio_mip0"), ("Memory ratio, full chain", "ratio_chain")):
    out += ["", "%s: thorough %.2fx to %.2fx, median %.2fx; exhaustive %.2fx to %.2fx, median %.2fx." % (
        name, min(r[k][0] for r in slim), max(r[k][0] for r in slim), med([r[k][0] for r in slim]),
        min(r[k][1] for r in slim), max(r[k][1] for r in slim), med([r[k][1] for r in slim]))]
open("results/figures/astc_exhaustive_table.md", "w").write("\n".join(out) + "\n")
json.dump(slim, open("results/astc_exhaustive_report.json", "w"), indent=1)
print("\n".join(out[-10:]))
