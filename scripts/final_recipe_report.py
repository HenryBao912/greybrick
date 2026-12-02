"""P12.8: the default recipe (full chain, 64,64 + 32,32 decoders, decay 2) on eight materials, from the command-line runs.

Usage: scripts/final_recipe_report.py render    filtered plane views of the eight folders against the ASTC chain of equal memory
       scripts/final_recipe_report.py table     write results/figures/final_recipe_table.md and results/final_recipe_report.json
"""
import json
import subprocess
import sys

MATERIALS = ["hutong_wall", "acg_tiles101", "acg_ground054", "acg_woodfloor051", "acg_fabric061", "acg_rock035",
             "acg_bark012", "standin_bricks"]
FOLDER = "%s_Amip2c32_d2_4.57bpp"
KEY = {"hutong_wall": "hutong2k", "standin_bricks": "standin2k"}


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}
    if sys.argv[1] == "render":
        for m in MATERIALS:
            subprocess.run([sys.executable, "scripts/render_plane_trilinear.py", "out/" + FOLDER % m, same[m]], check=True)
        return
    by_id = {r["run_id"]: r for r in runs}
    last = lambda name: ([r for r in runs if r["name"] == name] or [None])[-1]  # noqa: E731
    out = ["# The default recipe on eight materials: full mip chain, two decoders (64,64 and 32,32), decay 2, 2048", "",
           "From `compress.py --mips --two-decoders`: the numbers are decoded from the files on disk. All-channel PSNR, one seed.",
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.",
           "View = a ground plane in perspective with trilinear filtering, one camera (scripts/render_plane_trilinear.py).", "",
           "| material | chain bpp (run) | level 0: big, cheap, ASTC at equal chain memory (run) | levels 0 to 5 above ASTC: big, cheap | big on level 0 against the one-decoder chain (P12.6) | filtered view dB: big, mixed, cheap, ASTC (run) | view over ASTC: big, mixed, cheap |",
           "|" + "---|" * 7]
    slim = []
    for m in MATERIALS:
        two, view = last("cli_" + FOLDER % m), last("p12_3_plane_trilinear_" + FOLDER % m)
        if not two or not view:
            continue
        astc = by_id[same[m]]
        one = last("p12_6_chain_%s_d2" % KEY.get(m, m.replace("acg_", "")))
        a = [x["psnr_all"] for x in astc["mips"]]
        big, cheap = [x["psnr_all"] for x in two["mips"]], [x["psnr_all"] for x in two["mips_small"]]
        pol = view["policies"]
        v_astc = [v for k, v in pol.items() if k.startswith("astc")][0]["psnr_all"]
        row = {"material": m, "run": two["run_id"], "view_run": view["run_id"], "chain_bpp": two["bpp"], "bytes": two["bytes"],
               "file_equals_computed": two["bits"] == two["computed_bits"], "seconds": two["seconds"],
               "level0_big": big[0], "level0_cheap": cheap[0], "level0_astc": a[0],
               "levels_above_astc_big": sum(b > x for b, x in zip(big, a)), "levels_above_astc_cheap": sum(c > x for c, x in zip(cheap, a)),
               "big_level0_vs_one_decoder": big[0] - one["psnr_all"],
               "view": {k: pol[k]["psnr_all"] for k in ("big", "mixed", "small")}, "view_astc": v_astc,
               "view_cost": {k: pol[k]["madds_per_pixel"] for k in ("big", "mixed", "small")}}
        slim.append(row)
        out.append("| %s | %.3f (%s) | %.2f, %.2f, %.2f (%s) | %d of 6, %d of 6 | %+.2f | %.2f, %.2f, %.2f, %.2f (%s) | %+.2f, %+.2f, %+.2f |" % (
            m, two["bpp"], two["run_id"], big[0], cheap[0], a[0], astc["run_id"], row["levels_above_astc_big"],
            row["levels_above_astc_cheap"], row["big_level0_vs_one_decoder"], row["view"]["big"], row["view"]["mixed"],
            row["view"]["small"], v_astc, view["run_id"], row["view"]["big"] - v_astc, row["view"]["mixed"] - v_astc,
            row["view"]["small"] - v_astc))
    med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
    if slim:
        for name in ("big", "mixed", "small"):
            g = [r["view"][name] - r["view_astc"] for r in slim]
            out.append("")
            out.append("Filtered view over ASTC, %s: %+.2f to %+.2f dB, median %+.2f. Multiply-adds per pixel in this view (up to 8 decodes): %.0f." % (
                "cheap" if name == "small" else name, min(g), max(g), med(g), slim[0]["view_cost"][name]))
        gap = [r["view"]["big"] - r["view"]["mixed"] for r in slim]
        out += ["", "Mixed below big in the view: %.2f to %.2f dB, median %.2f. Files equal to the computed size: %d of %d." % (
            min(gap), max(gap), med(gap), sum(r["file_equals_computed"] for r in slim), len(slim))]
    open("results/figures/final_recipe_table.md", "w").write("\n".join(out) + "\n")
    json.dump(slim, open("results/final_recipe_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
