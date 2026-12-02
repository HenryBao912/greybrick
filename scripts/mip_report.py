"""Full mip chain, 2048: codec A (shared grids, P10.3) against ASTC with a full chain.

Usage: scripts/mip_report.py [CHANNELS] [quality|mobile]   defaults: 8 quality
Rules, the same for every material:
  ASTC at equal memory  = chain of the best mip-0 row whose bpp is at most 0.75 x 1.01 x our chain bpp
                          (a chain costs ASTC 4/3 of mip 0; ASTC may use up to 1% more chain bits than we do)
                          If ASTC has no row that small, its cheapest row is used and the chain bpp column shows it.
  ASTC at equal quality = chain of the cheapest mip-0 row whose level-0 PSNR is at least our level-0 PSNR
Chain bpp = all stored bits of all levels / texels of level 0.
Writes results/figures/mip_table.md and results/mip_report.json (suffix _c5 or _mobile for the other settings).
"""
import json
import sys

CH = int(sys.argv[1]) if len(sys.argv) > 1 else 8
DEC = sys.argv[2] if len(sys.argv) > 2 else "quality"
SUFFIX = ("" if CH == 8 else "_c%d" % CH) + ("" if DEC == "quality" else "_mobile")
KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
FLAT = {"hutong_wall": "p5_A%s_hutong2k_c%d" % (DEC, CH), "standin_bricks": "p5_A%s_standin2k_c%d" % (DEC, CH)}


def chain_of(runs, material, blocks):
    """The ASTC chain run with these block sizes, or None if it was not run."""
    hits = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048
            and r["mip"].startswith("full chain") and r["config"]["blocks"] == blocks]
    return hits[-1] if hits else None


def levels(rec):
    return " | ".join("%.2f" % m["psnr_all"] for m in rec["mips"])


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    rows = []
    for key, material in KEYS.items():
        mine = [r for r in runs if r["name"] == "p10_3_mip_%s_c%d_s96k_d4_lb4%s" % (key, CH, "" if DEC == "quality" else "_mobile")]
        if not mine:
            continue
        ours = mine[-1]
        flat_name = FLAT.get(material, "p9_A%s_%s_c%d" % (DEC, key, CH))
        no_mips = [r for r in runs if r["name"] == flat_name and r["material"] == material][-1]
        flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048
                and r["mip"] == "0 only"]
        within = [r for r in flat if r["bpp"] <= ours["bpp"] * 1.01 * 0.75]
        # ASTC's floor is 12x12 blocks everywhere. Below it there is no row, so its cheapest row is used (it then has more bits).
        same_bits = max(within, key=lambda r: r["psnr_all"]) if within else min(flat, key=lambda r: r["bpp"])
        enough = min((r for r in flat if r["psnr_all"] >= ours["psnr_all"]), key=lambda r: r["bpp"])
        enough_flat = min((r for r in flat if r["psnr_all"] >= no_mips["psnr_all"]), key=lambda r: r["bpp"])
        # The mip-0-only comparison of the earlier tables: ASTC's best row with at most 4.2 bpp (2.7 at 5 channels, 6.2 at 12).
        flat_same = max((r for r in flat if r["bpp"] <= {8: 4.2, 5: 2.7, 12: 6.2}[CH]), key=lambda r: r["psnr_all"])
        a_same, a_enough = chain_of(runs, material, same_bits["config"]["blocks"]), chain_of(runs, material, enough["config"]["blocks"])
        if not a_same or not a_enough:
            print("missing ASTC chain for", key)
            continue
        rows.append({"key": key, "material": material, "ours": ours, "no_mips": no_mips, "astc_same": a_same,
                     "astc_enough": a_enough, "ratio_chain": a_enough["bpp"] / ours["bpp"],
                     "ratio_mip0_only": enough_flat["bpp"] / no_mips["bpp"],
                     "gain0": ours["psnr_all"] - a_same["psnr_all"], "gain0_mip0_only": no_mips["psnr_all"] - flat_same["psnr_all"],
                     "worst_level_gain": min(o["psnr_all"] - a["psnr_all"] for o, a in zip(ours["mips"], a_same["mips"])),
                     "worst_level_vs_equal_quality": min(o["psnr_all"] - a["psnr_all"] for o, a in zip(ours["mips"], a_enough["mips"]))})
    out = ["# Full mip chain, 2048: codec A (MLP %s, %d channels, shared grids, 4-bit small grids) against ASTC" % (
        "64,64" if DEC == "quality" else "16,16", CH), "",
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.",
           "Chain bpp = all bits of all levels / texels of level 0. Level 0 is 2048x2048, level 5 is 64x64.", "",
           "## Summary", "",
           "| material | ours: chain bpp (run) | ours: level 0 dB | cost of the chain on level 0 dB | gain on level 0 at equal chain memory dB (mip 0 only: earlier table) | smallest gain on levels 0 to 5 dB | ASTC chain bpp for our level-0 quality (run) | memory ratio, full chain (mip 0 only) | our worst level against that ASTC chain dB |",
           "|" + "---|" * 9]
    for r in rows:
        out.append("| %s | %.2f (%s) | %.2f | %+.2f | %+.2f (%+.2f) | %+.2f | %.2f (%s) | %.2fx (%.2fx) | %+.2f |" % (
            r["material"], r["ours"]["bpp"], r["ours"]["run_id"], r["ours"]["psnr_all"],
            r["ours"]["psnr_all"] - r["no_mips"]["psnr_all"], r["gain0"], r["gain0_mip0_only"], r["worst_level_gain"],
            r["astc_enough"]["bpp"], r["astc_enough"]["run_id"], r["ratio_chain"], r["ratio_mip0_only"],
            r["worst_level_vs_equal_quality"]))
    ratios, gains = sorted(r["ratio_chain"] for r in rows), sorted(r["gain0"] for r in rows)
    med = lambda v: (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2.0  # noqa: E731
    if rows:
        out += ["", "Level-0 gain at equal chain memory: %+.2f to %+.2f dB, median %+.2f. Memory ratio with the full chain: %.2fx to %.2fx, median %.2fx (%d materials)." % (
            gains[0], gains[-1], med(gains), ratios[0], ratios[-1], med(ratios), len(rows))]
    out += ["", "## PSNR per level (all channels), ours against the ASTC chain of equal memory", "",
            "| material | codec (chain bpp, run) | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 |", "|" + "---|" * 8]
    for r in rows:
        out.append("| %s | ours (%.2f, %s) | %s |" % (r["material"], r["ours"]["bpp"], r["ours"]["run_id"], levels(r["ours"])))
        out.append("| | ASTC (%.2f, %s) | %s |" % (r["astc_same"]["bpp"], r["astc_same"]["run_id"], levels(r["astc_same"])))
    open("results/figures/mip_table%s.md" % SUFFIX, "w").write("\n".join(out) + "\n")
    slim = [{"material": r["material"], "ours": r["ours"]["run_id"], "ours_chain_bpp": r["ours"]["bpp"],
             "no_mips": r["no_mips"]["run_id"], "astc_same_bits": r["astc_same"]["run_id"],
             "astc_equal_quality": r["astc_enough"]["run_id"], "astc_equal_quality_chain_bpp": r["astc_enough"]["bpp"],
             "ratio_chain": r["ratio_chain"], "ratio_mip0_only": r["ratio_mip0_only"], "gain_level0_db": r["gain0"],
             "gain_level0_mip0_only_db": r["gain0_mip0_only"], "worst_level_gain_db": r["worst_level_gain"],
             "worst_level_vs_equal_quality_db": r["worst_level_vs_equal_quality"]} for r in rows]
    json.dump(slim, open("results/mip_report%s.json" % SUFFIX, "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
