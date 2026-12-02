"""Two decoders on one set of latents (P11.5), 2048, mip 0 only: one file, decoded at two costs.

Usage: scripts/two_decoder_report.py RUN_TAIL     e.g. "_lw0.3" (the tail of the run names after the material)
For every material: the file's bpp, each decoder's PSNR, the same decoder trained alone (its own file),
and ASTC's best mip-0 row with at most 4.2 bpp (the rule of results/figures/materials_table.md).
Writes results/figures/two_decoder_table.md and results/two_decoder_report.json.
"""
import json
import sys

TAIL = sys.argv[1] if len(sys.argv) > 1 else ""
C32 = "a32" in TAIL            # the cheap decoder is 32,32: its own reference runs and its own output files
SUFFIX = "_c32" if C32 else ""
KEYS = {"hutong": ("hutong_wall", "p5_A%s_hutong2k_c8"), "acg_tiles101": ("acg_tiles101", "p9_A%s_tiles101_c8"),
        "acg_ground054": ("acg_ground054", "p9_A%s_ground054_c8"), "acg_woodfloor051": ("acg_woodfloor051", "p9_A%s_woodfloor051_c8"),
        "acg_fabric061": ("acg_fabric061", "p9_A%s_fabric061_c8"), "acg_rock035": ("acg_rock035", "p9_A%s_rock035_c8"),
        "acg_bark012": ("acg_bark012", "p9_A%s_bark012_c8"), "standin": ("standin_bricks", "p5_A%s_standin2k_c8")}


def last(runs, name, material):
    hits = [r for r in runs if r["name"] == name and r["material"] == material and r["resolution"] == 2048]
    return hits[-1] if hits else None


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    rows = []
    for key, (material, alone) in KEYS.items():
        big = last(runs, "p11_two_%s2k%s" % (key, TAIL), material)
        small = last(runs, "p11_two_%s2k%s_small" % (key, TAIL), material)
        if not big or not small:
            continue
        big_alone = last(runs, alone % "quality", material)
        small_alone = last(runs, "p11_alone32_%s2k" % key, material) if C32 else last(runs, alone % "mobile", material)
        flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048
                and r["mip"] == "0 only" and r["bpp"] <= 4.2]
        astc = max(flat, key=lambda r: r["psnr_all"])
        rows.append({"material": material, "big": big, "small": small, "big_alone": big_alone, "small_alone": small_alone, "astc": astc})
    out = ["# One file, two decode costs: 64,64 and %s MLPs on the same latents (run names end in \"%s\")" % ("32,32" if C32 else "16,16", TAIL), "",
           "2048x2048, mip 0 only, all-channel PSNR. Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.",
           "\"Alone\" = the same decoder trained with its own latents, in its own file (earlier runs). One seed unless stated.", "",
           "| material | file bpp (run) | big decoder dB, %d multiply-adds | against big alone | small decoder dB, %d multiply-adds (run) | against small alone | ASTC dB at its bpp (run) | big over ASTC | small over ASTC |" % (
               rows[0]["big"]["mlp_madds"], rows[0]["small"]["mlp_madds"]) if rows else "", "|" + "---|" * 9]
    for r in rows:
        out.append("| %s | %.3f (%s) | %.2f | %+.2f (%s) | %.2f (%s) | %+.2f (%s) | %.2f at %.2f (%s) | %+.2f | %+.2f |" % (
            r["material"], r["big"]["bpp"], r["big"]["run_id"], r["big"]["psnr_all"],
            r["big"]["psnr_all"] - r["big_alone"]["psnr_all"], r["big_alone"]["run_id"],
            r["small"]["psnr_all"], r["small"]["run_id"], r["small"]["psnr_all"] - r["small_alone"]["psnr_all"],
            r["small_alone"]["run_id"], r["astc"]["psnr_all"], r["astc"]["bpp"], r["astc"]["run_id"],
            r["big"]["psnr_all"] - r["astc"]["psnr_all"], r["small"]["psnr_all"] - r["astc"]["psnr_all"]))
    if rows:
        d_big = sorted(r["big"]["psnr_all"] - r["big_alone"]["psnr_all"] for r in rows)
        d_small = sorted(r["small"]["psnr_all"] - r["small_alone"]["psnr_all"] for r in rows)
        g_small = sorted(r["small"]["psnr_all"] - r["astc"]["psnr_all"] for r in rows)
        med = lambda v: (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2.0  # noqa: E731
        out += ["", "Big decoder against big alone: %+.2f to %+.2f dB, median %+.2f. Small decoder against small alone: %+.2f to %+.2f dB, median %+.2f. Small decoder over ASTC: %+.2f to %+.2f dB, median %+.2f (%d materials)." % (
            d_big[0], d_big[-1], med(d_big), d_small[0], d_small[-1], med(d_small), g_small[0], g_small[-1], med(g_small), len(rows))]
    open("results/figures/two_decoder_table%s.md" % SUFFIX, "w").write("\n".join(out) + "\n")
    slim = [{"material": r["material"], "big": r["big"]["run_id"], "small": r["small"]["run_id"], "file_bpp": r["big"]["bpp"],
             "big_alone": r["big_alone"]["run_id"], "small_alone": r["small_alone"]["run_id"], "astc": r["astc"]["run_id"],
             "big_db": r["big"]["psnr_all"], "small_db": r["small"]["psnr_all"],
             "big_vs_alone_db": r["big"]["psnr_all"] - r["big_alone"]["psnr_all"],
             "small_vs_alone_db": r["small"]["psnr_all"] - r["small_alone"]["psnr_all"],
             "big_over_astc_db": r["big"]["psnr_all"] - r["astc"]["psnr_all"],
             "small_over_astc_db": r["small"]["psnr_all"] - r["astc"]["psnr_all"]} for r in rows]
    json.dump(slim, open("results/two_decoder_report%s.json" % SUFFIX, "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
