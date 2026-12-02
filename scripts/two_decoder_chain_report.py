"""Full mip chain with two decoders on the same latents (P11.6), 2048: PSNR per level for each decoder.

Usage: scripts/two_decoder_chain_report.py [WEIGHT]     default 0.3
Per material, levels 0 to 5: the big and the cheap decoder of the two-decoder file, the same decoders
trained alone with their own chain (P10.3b, P10.4), and the ASTC chain of equal memory (the rows of
results/mip_report.json). "Mixed" = big decoder on level 0, cheap decoder on every other level.
Writes results/figures/two_decoder_chain_table.md and results/two_decoder_chain_report.json.
"""
import json
import sys

WEIGHT = sys.argv[1] if len(sys.argv) > 1 else "0.3"
KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}


def cells(levels):
    return " | ".join("%.2f" % v for v in levels)


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    by_id = {r["run_id"]: r for r in runs}
    astc_of = {row["material"]: by_id[row["astc_same_bits"]] for row in json.load(open("results/mip_report.json"))}
    last = lambda name: ([r for r in runs if r["name"] == name] or [None])[-1]  # noqa: E731
    out = ["# Full mip chain, 2048: one file with two decoders (64,64 and 16,16), weight %s" % WEIGHT, "",
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR in dB.",
           "Chain bpp = all bits of all levels / texels of level 0. \"Alone\" = that decoder trained with its own chain file. One seed.", "",
           "| material | decoder (chain bpp, run) | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 |", "|" + "---|" * 8]
    slim = []
    for key, material in KEYS.items():
        two = last("p11_6_chain_%s_lw%s" % (key, WEIGHT))
        if not two:
            continue
        big_alone, small_alone = last("p10_3_mip_%s_c8_s96k_d4_lb4" % key), last("p10_3_mip_%s_c8_s96k_d4_lb4_mobile" % key)
        astc = astc_of[material]
        big = [m["psnr_all"] for m in two["mips"]]
        small = [m["psnr_all"] for m in two["mips_small"]]
        a = [m["psnr_all"] for m in astc["mips"]]
        mixed = [big[0]] + small[1:]
        out.append("| %s | two decoders, big (%.2f, %s) | %s |" % (material, two["bpp"], two["run_id"], cells(big)))
        out.append("| | two decoders, cheap (same file) | %s |" % cells(small))
        out.append("| | big alone (%.2f, %s) | %s |" % (big_alone["bpp"], big_alone["run_id"], cells(m["psnr_all"] for m in big_alone["mips"])))
        out.append("| | cheap alone (%.2f, %s) | %s |" % (small_alone["bpp"], small_alone["run_id"], cells(m["psnr_all"] for m in small_alone["mips"])))
        out.append("| | ASTC chain (%.2f, %s) | %s |" % (astc["bpp"], astc["run_id"], cells(a)))
        slim.append({"material": material, "two": two["run_id"], "chain_bpp": two["bpp"], "big_alone": big_alone["run_id"],
                     "small_alone": small_alone["run_id"], "astc": astc["run_id"],
                     "big_level0_vs_alone_db": big[0] - big_alone["mips"][0]["psnr_all"],
                     "small_vs_alone_worst_db": min(s - m["psnr_all"] for s, m in zip(small, small_alone["mips"])),
                     "small_vs_alone_level0_db": small[0] - small_alone["mips"][0]["psnr_all"],
                     "mixed_over_astc_by_level_db": [m - v for m, v in zip(mixed, a)],
                     "small_over_astc_by_level_db": [s - v for s, v in zip(small, a)],
                     "big_over_astc_by_level_db": [b - v for b, v in zip(big, a)]})
    if slim:
        out += ["", "## Summary", "",
                "| material | big, level 0, against big alone | cheap, level 0, against cheap alone | cheap against cheap alone, worst level | mixed over ASTC: level 0 | mixed over ASTC: smallest of levels 1 to 5 | cheap over ASTC: level 0 |",
                "|" + "---|" * 7]
        for s in slim:
            out.append("| %s | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f |" % (
                s["material"], s["big_level0_vs_alone_db"], s["small_vs_alone_level0_db"], s["small_vs_alone_worst_db"],
                s["mixed_over_astc_by_level_db"][0], min(s["mixed_over_astc_by_level_db"][1:]), s["small_over_astc_by_level_db"][0]))
        below = sum(1 for s in slim for g in s["mixed_over_astc_by_level_db"] if g < 0)
        out += ["", "Mixed (big on level 0, cheap on levels 1 to 5) is below the ASTC chain of equal memory on %d of %d material and level pairs." % (
            below, 6 * len(slim))]
    open("results/figures/two_decoder_chain_table.md", "w").write("\n".join(out) + "\n")
    json.dump(slim, open("results/two_decoder_chain_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
