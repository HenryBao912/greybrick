"""P14.1: a second seed of the tool's default file (full chain, 64,64 and 32,32 decoders, decay 2), eight materials.

Usage: scripts/p14_1_seed_report.py
Seed 0: the command-line runs of P12.8 (cli_<material>_Amip2c32_d2_4.57bpp) and their filtered views.
Seed 1: experiments/p11_6_chain.py with SEED=1 AUX=32,32 DECAY=2 OUT=1, and the same filtered view.
The view is scripts/render_plane_trilinear.py against the ASTC -thorough chain of equal memory.
Writes results/figures/default_file_seeds_table.md.
"""
import json

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    last = lambda name: [r for r in runs if r["name"] == name][-1]  # noqa: E731
    rows = []
    for key, material in KEYS.items():
        names = ["cli_%s_Amip2c32_d2_4.57bpp" % material, "p11_6_chain_%s_lw0.3_a32_d2_seed1" % key]
        views = ["p12_3_plane_trilinear_%s_Amip2c32_d2_4.57bpp" % material, "p12_3_plane_trilinear_" + names[1]]
        row = {"material": material, "file": [last(n) for n in names], "view": [last(n) for n in views]}
        for v in row["view"]:
            v["astc"] = [p for k, p in v["policies"].items() if k.startswith("astc")][0]["psnr_all"]
        rows.append(row)
    out = ["# The tool's default file over two seeds: full mip chain, 64,64 and 32,32 decoders, decay 2, 2048, eight materials", "",
           "Seed 0 from `compress.py --mips --two-decoders` (P12.8), seed 1 from `experiments/p11_6_chain.py` (P14.1). %.3f chain bpp." % rows[0]["file"][1]["bpp"],
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, full chain.",
           "View = a ground plane in perspective with trilinear filtering, one camera, against ASTC -thorough at equal chain memory.",
           "Each cell: seed 0, seed 1.", "",
           "| material | runs | level 0, big decoder | level 0, 32,32 decoder | view over ASTC: big | view over ASTC: mixed | view over ASTC: 32,32 everywhere | mixed below big in the view |",
           "|" + "---|" * 8]
    pair = lambda f: ", ".join(f)  # noqa: E731
    for r in rows:
        f, v = r["file"], r["view"]
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["material"], pair("%s, view %s" % (a["run_id"], b["run_id"]) for a, b in zip(f, v)),
            pair("%.2f" % a["psnr_all"] for a in f), pair("%.2f" % a["mips_small"][0]["psnr_all"] for a in f),
            pair("%+.2f" % (b["policies"]["big"]["psnr_all"] - b["astc"]) for b in v),
            pair("%+.2f" % (b["policies"]["mixed"]["psnr_all"] - b["astc"]) for b in v),
            pair("%+.2f" % (b["policies"]["small"]["psnr_all"] - b["astc"]) for b in v),
            pair("%.2f" % (b["policies"]["big"]["psnr_all"] - b["policies"]["mixed"]["psnr_all"]) for b in v)))
    d_big = [abs(r["file"][1]["psnr_all"] - r["file"][0]["psnr_all"]) for r in rows]
    d_small = [abs(r["file"][1]["mips_small"][0]["psnr_all"] - r["file"][0]["mips_small"][0]["psnr_all"]) for r in rows]
    out.append("")
    out.append("Largest difference between the seeds on level 0: big decoder %.2f dB, 32,32 decoder %.2f dB." % (max(d_big), max(d_small)))
    for s in (0, 1):
        cheap = [r["view"][s]["policies"]["small"]["psnr_all"] - r["view"][s]["astc"] for r in rows]
        gap = [r["view"][s]["policies"]["big"]["psnr_all"] - r["view"][s]["policies"]["mixed"]["psnr_all"] for r in rows]
        out.append("Seed %d: 32,32 everywhere over ASTC in the view %+.2f to %+.2f dB, median %+.2f; mixed below big %.2f to %.2f dB, median %.2f." % (
            s, min(cheap), max(cheap), med(cheap), min(gap), max(gap), med(gap)))
    open("results/figures/default_file_seeds_table.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
