"""P12.6: the headline chain recipe at mip_decay 4 and 2 on eight materials: levels, memory ratio, filtered view.

Usage: scripts/p12_6_report.py render    run scripts/render_plane_trilinear.py on the 16 saved folders (CPU only)
       scripts/p12_6_report.py table     write results/figures/chain_decay_table.md and results/chain_decay_report.json
ASTC at equal memory = the chain rows of results/mip_report.json. ASTC at equal quality = the chain of the cheapest
mip-0 row whose level-0 PSNR reaches ours (the rule of scripts/mip_report.py).
"""
import json
import subprocess
import sys

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}
    if sys.argv[1] == "render":
        for decay in (4, 2):
            for key, material in KEYS.items():
                subprocess.run([sys.executable, "scripts/render_plane_trilinear.py", "out/p12_6_chain_%s_d%d" % (key, decay),
                                same[material]], check=True)
        return
    by_id = {r["run_id"]: r for r in runs}
    last = lambda name: ([r for r in runs if r["name"] == name] or [None])[-1]  # noqa: E731
    rows = []
    for key, material in KEYS.items():
        astc = by_id[same[material]]
        flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048 and r["mip"] == "0 only"]
        row = {"material": material, "astc_same": astc["run_id"], "astc_level0": astc["mips"][0]["psnr_all"]}
        for decay in (4, 2):
            ours, view = last("p12_6_chain_%s_d%d" % (key, decay)), last("p12_3_plane_trilinear_p12_6_chain_%s_d%d" % (key, decay))
            if not ours or not view:
                break
            enough = min((r for r in flat if r["psnr_all"] >= ours["psnr_all"]), key=lambda r: r["bpp"])
            chain = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048
                     and r["mip"].startswith("full chain") and r["config"]["blocks"] == enough["config"]["blocks"]]
            pol = view["policies"]
            row["d%d" % decay] = {
                "run": ours["run_id"], "view_run": view["run_id"], "bpp": ours["bpp"], "level0": ours["psnr_all"],
                "gain0": ours["psnr_all"] - astc["mips"][0]["psnr_all"],
                "worst_level_gain": min(o["psnr_all"] - a["psnr_all"] for o, a in zip(ours["mips"], astc["mips"])),
                "ratio": chain[-1]["bpp"] / ours["bpp"] if chain else None, "astc_equal_quality": chain[-1]["run_id"] if chain else None,
                "view": pol["big"]["psnr_all"], "view_astc": [v for k, v in pol.items() if k.startswith("astc")][0]["psnr_all"]}
        else:
            rows.append(row)
    out = ["# The chain recipe at two sampling settings, 2048, one 64,64 decoder, 4.57 chain bpp, full chain", "",
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, one seed.",
           "Decay 4 = every texel of the chain sampled equally often (the recipe of the headline table). Decay 2 = far levels sampled more.",
           "View = a ground plane in perspective with trilinear filtering (scripts/render_plane_trilinear.py), one camera, against the ASTC chain of equal memory.", "",
           "| material | level 0 dB: decay 4, decay 2 | level 0 over ASTC at equal chain memory: 4, 2 | memory ratio at equal level-0 quality: 4, 2 | smallest gain over ASTC on levels 0 to 5: 4, 2 | filtered view dB: 4, 2, ASTC | view over ASTC: 4, 2 |",
           "|" + "---|" * 7]
    fmt = lambda v: "n/a" if v is None else "%.2fx" % v  # noqa: E731
    for r in rows:
        a, b = r["d4"], r["d2"]
        out.append("| %s | %.2f (%s), %.2f (%s) | %+.2f, %+.2f | %s, %s | %+.2f, %+.2f | %.2f (%s), %.2f (%s), %.2f | %+.2f, %+.2f |" % (
            r["material"], a["level0"], a["run"], b["level0"], b["run"], a["gain0"], b["gain0"], fmt(a["ratio"]), fmt(b["ratio"]),
            a["worst_level_gain"], b["worst_level_gain"], a["view"], a["view_run"], b["view"], b["view_run"], a["view_astc"],
            a["view"] - a["view_astc"], b["view"] - b["view_astc"]))
    med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
    if rows:
        for name, d in (("Decay 4", "d4"), ("Decay 2", "d2")):
            g0, gv = [r[d]["gain0"] for r in rows], [r[d]["view"] - r[d]["view_astc"] for r in rows]
            ratios = [r[d]["ratio"] for r in rows if r[d]["ratio"]]
            out.append("")
            out.append("%s: level 0 over ASTC %+.2f to %+.2f dB, median %+.2f; memory ratio %.2fx to %.2fx, median %.2fx (%d of %d materials have the ASTC chain); filtered view over ASTC %+.2f to %+.2f dB, median %+.2f." % (
                name, min(g0), max(g0), med(g0), min(ratios), max(ratios), med(ratios), len(ratios), len(rows), min(gv), max(gv), med(gv)))
    open("results/figures/chain_decay_table.md", "w").write("\n".join(out) + "\n")
    json.dump(rows, open("results/chain_decay_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
