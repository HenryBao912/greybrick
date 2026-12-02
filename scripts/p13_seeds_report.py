"""P13.2: the headline chain recipe over two seeds, decay 4 and decay 2, eight materials.

Usage: scripts/p13_seeds_report.py render    filtered plane views of the seed-1 and seed-2 folders (CPU only)
       scripts/p13_seeds_report.py table     write results/figures/chain_seeds_table.md and results/chain_seeds_report.json
Seed 0 = the P12.6 runs. ASTC rows as in scripts/p12_6_report.py. The published tables are not touched.
"""
import json
import subprocess
import sys

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
SEEDS = (0, 1, 2)   # the table uses the seeds that exist for every material and both decays


def name_of(key, decay, seed):
    return "p12_6_chain_%s_d%d%s" % (key, decay, "_seed%d" % seed if seed else "")


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}
    if sys.argv[1] == "render":
        for seed in [int(v) for v in sys.argv[2:]] or SEEDS[1:2]:    # default: seed 1 (the queue that was already running)
            for decay in (4, 2):
                for key, material in KEYS.items():
                    subprocess.run([sys.executable, "scripts/render_plane_trilinear.py", "out/" + name_of(key, decay, seed),
                                    same[material]], check=True)
        return
    by_id = {r["run_id"]: r for r in runs}
    last = lambda name: ([r for r in runs if r["name"] == name] or [None])[-1]  # noqa: E731
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
    names = {r["name"] for r in runs}
    seeds = [sd for sd in SEEDS if all(name_of(k, d, sd) in names and "p12_3_plane_trilinear_" + name_of(k, d, sd) in names
                                       for k in KEYS for d in (4, 2))]
    rows = []
    for key, material in KEYS.items():
        astc = by_id[same[material]]
        flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048 and r["mip"] == "0 only"]
        row = {"material": material, "astc_level0": astc["mips"][0]["psnr_all"]}
        for decay in (4, 2):
            d = {"runs": [], "level0": [], "ratio": [], "view": [], "view_gain": [], "levels_above_astc": []}
            for seed in seeds:
                ours, view = last(name_of(key, decay, seed)), last("p12_3_plane_trilinear_" + name_of(key, decay, seed))
                if not ours or not view:
                    continue
                enough = min((r for r in flat if r["psnr_all"] >= ours["psnr_all"]), key=lambda r: r["bpp"])
                chain = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048
                         and r["mip"].startswith("full chain") and r["config"]["blocks"] == enough["config"]["blocks"]]
                pol = view["policies"]
                d["runs"].append(ours["run_id"])
                d["level0"].append(ours["psnr_all"])
                d["ratio"].append(chain[-1]["bpp"] / ours["bpp"] if chain else None)
                d["view"].append(pol["big"]["psnr_all"])
                d["view_gain"].append(pol["big"]["psnr_all"] - [v for k, v in pol.items() if k.startswith("astc")][0]["psnr_all"])
                d["levels_above_astc"].append(sum(o["psnr_all"] > a["psnr_all"] for o, a in zip(ours["mips"], astc["mips"])))
            row["d%d" % decay] = d
        if all(len(row["d%d" % dec]["level0"]) == len(seeds) for dec in (4, 2)):
            rows.append(row)
    out = ["# The headline chain recipe over several seeds: decay 4 against decay 2, 2048, one 64,64 decoder, 4.57 chain bpp, full chain", "",
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR. Seeds: %s." % ", ".join(str(sd) for sd in seeds),
           "Level 0 over ASTC = against the ASTC chain of equal memory. Ratio = ASTC's chain bpp at our level-0 quality / our chain bpp, per seed (it moves in steps of ASTC's block sizes).",
           "View = the filtered ground-plane view (scripts/render_plane_trilinear.py), ours over the ASTC chain of equal memory.", ""]
    for decay in (4, 2):
        k = "d%d" % decay
        out += ["## Decay %d" % decay, "",
                "| material | level 0 dB, all seeds (runs) | mean | spread | mean over ASTC | memory ratio, all seeds | view over ASTC, all seeds | mean | levels 0 to 5 above ASTC, all seeds |",
                "|" + "---|" * 9]
        for r in rows:
            d = r[k]
            out.append("| %s | %s (%s) | %.2f | %.2f | %+.2f | %s | %s | %+.2f | %s |" % (
                r["material"], ", ".join("%.2f" % v for v in d["level0"]), ", ".join(d["runs"]), mean(d["level0"]),
                max(d["level0"]) - min(d["level0"]), mean(d["level0"]) - r["astc_level0"],
                ", ".join("n/a" if v is None else "%.2fx" % v for v in d["ratio"]),
                ", ".join("%+.2f" % v for v in d["view_gain"]), mean(d["view_gain"]), ", ".join(str(v) for v in d["levels_above_astc"])))
        if rows:
            g0 = [mean(r[k]["level0"]) - r["astc_level0"] for r in rows]
            gv = [mean(r[k]["view_gain"]) for r in rows]
            ratios = [mean([v for v in r[k]["ratio"] if v]) for r in rows]
            below = sum(6 - v for r in rows for v in r[k]["levels_above_astc"])
            out += ["", "Decay %d, seed means over %d materials: level 0 over ASTC %+.2f to %+.2f dB, median %+.2f; memory ratio %.2fx to %.2fx, median %.2fx; view over ASTC %+.2f to %+.2f dB, median %+.2f. Largest seed spread on level 0: %.2f dB. Levels below ASTC: %d of %d." % (
                decay, len(rows), min(g0), max(g0), med(g0), min(ratios), max(ratios), med(ratios), min(gv), max(gv), med(gv),
                max(max(r[k]["level0"]) - min(r[k]["level0"]) for r in rows), below, 6 * len(seeds) * len(rows)), ""]
    if rows:
        out += ["## Decay 2 minus decay 4, seed means", "", "| material | level 0 dB | filtered view dB | view seed spread: decay 4, decay 2 |", "|---|---|---|---|"]
        for r in rows:
            a, b = r["d4"], r["d2"]
            out.append("| %s | %+.2f | %+.2f | %.2f, %.2f |" % (r["material"], mean(b["level0"]) - mean(a["level0"]), mean(b["view"]) - mean(a["view"]),
                                                             max(a["view"]) - min(a["view"]), max(b["view"]) - min(b["view"])))
    open("results/figures/chain_seeds_table.md", "w").write("\n".join(out) + "\n")
    json.dump(rows, open("results/chain_seeds_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
