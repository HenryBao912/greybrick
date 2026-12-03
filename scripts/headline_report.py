"""The headline table (the full chain with decay 2), against ASTC -thorough and -exhaustive.

Usage: scripts/headline_report.py
Ours: the decay-2 chain runs p12_6_chain_<material>_d2 (seed 0) and _seed1, _seed2 (P12.6, P13.2): 2048, one 64,64 decoder,
8 channels, 4-bit small grids, 4.57 chain bpp. Every seed that exists for all eight materials is used.
ASTC -thorough: the published rules on the measured rows of results/runs.jsonl (as scripts/mip_report.py).
ASTC -exhaustive: the same rules on all 216 mixes of results/astc_exhaustive_mixes.json (P13.5).
  equal chain memory  = ASTC's best mix whose mip-0 bpp is at most 0.75 x 1.01 x our chain bpp, with the same blocks on every level
  equal quality       = ASTC's cheapest mix whose level-0 PSNR reaches ours; memory ratio = its chain bpp / our chain bpp
ASTC -exhaustive, best layout: the same two rules on every mix of the five texture layouts of P18
  (results/astc_layout_mixes.json, written by scripts/astc_layouts_report.py; left out when that file does not exist).
  This is the strongest ASTC in the repo, and the summary names it first.
  "on a line" = ASTC's chain bpp at exactly our level-0 PSNR, on a straight line between two mixes of its frontier.
Writes results/figures/headline_table.md and results/headline_report.json.
"""
import json
import math
import os

from astc_layouts_report import frontier_bpp

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
SIZE = 2048
mean = lambda v: sum(v) / len(v)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def chain_bpp(blocks):
    """Bits of a full ASTC chain with these block sizes / texels of level 0: 128 bits per block on every level, exact."""
    return sum(128 * math.ceil((SIZE >> k) / int(b.split("x")[0])) ** 2 for k in range(12) for b in blocks) / SIZE ** 2


def name_of(key, seed):
    return "p12_6_chain_%s_d2%s" % (key, "_seed%d" % seed if seed else "")


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    by_id = {r["run_id"]: r for r in runs}
    names = {r["name"] for r in runs}
    last = lambda name: [r for r in runs if r["name"] == name][-1]  # noqa: E731
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}
    mixes = json.load(open("results/astc_exhaustive_mixes.json"))
    layouts = json.load(open("results/astc_layout_mixes.json")) if os.path.exists("results/astc_layout_mixes.json") else None
    if layouts and not all(m in layouts for m in KEYS.values()):
        layouts = None
    seeds = [s for s in (0, 1, 2) if all(name_of(k, s) in names and "p12_3_plane_trilinear_" + name_of(k, s) in names for k in KEYS)]
    rows = []
    for key, material in KEYS.items():
        astc_t = by_id[same[material]]
        flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == SIZE and r["mip"] == "0 only"]
        row = {"material": material, "runs": [], "level0": [], "gain_t": [], "gain_e": [], "ratio_t": [], "ratio_e": [],
               "above_t": [], "above_e": [], "view_gain": [], "astc_bpp_t": [], "astc_bpp_e": [],
               "gain_b": [], "ratio_b": [], "above_b": [], "astc_bpp_b": [], "ratio_line_b": [], "over_b": [], "mix_b": []}
        for seed in seeds:
            ours = last(name_of(key, seed))
            view = last("p12_3_plane_trilinear_" + name_of(key, seed))["policies"]
            eq_e = max((m for m in mixes[material] if m["bpp"] <= ours["bpp"] * 1.01 * 0.75), key=lambda m: m["psnr"][0])
            enough_t = min((r for r in flat if r["psnr_all"] >= ours["psnr_all"]), key=lambda r: r["bpp"])
            enough_e = min((m for m in mixes[material] if m["psnr"][0] >= ours["psnr_all"]), key=lambda m: m["bpp"])
            row["runs"].append(ours["run_id"])
            row["bpp"] = ours["bpp"]
            row["level0"].append(ours["psnr_all"])
            row["gain_t"].append(ours["psnr_all"] - astc_t["mips"][0]["psnr_all"])
            row["gain_e"].append(ours["psnr_all"] - eq_e["psnr"][0])
            row["astc_bpp_t"].append(chain_bpp(enough_t["config"]["blocks"].values()))
            row["astc_bpp_e"].append(enough_e["chain_bpp"])
            row["ratio_t"].append(row["astc_bpp_t"][-1] / ours["bpp"])
            row["ratio_e"].append(row["astc_bpp_e"][-1] / ours["bpp"])
            row["above_t"].append(sum(o["psnr_all"] > a["psnr_all"] for o, a in zip(ours["mips"], astc_t["mips"])))
            row["above_e"].append(sum(o["psnr_all"] > a for o, a in zip(ours["mips"], eq_e["psnr"])))
            if layouts:
                all_mixes = layouts[material]
                eq_b = max((m for m in all_mixes if m["bpp"] <= ours["bpp"] * 1.01 * 0.75), key=lambda m: m["psnr"][0])
                enough_b = min((m for m in all_mixes if m["psnr"][0] >= ours["psnr_all"]), key=lambda m: m["chain_bpp"])
                row["gain_b"].append(ours["psnr_all"] - eq_b["psnr"][0])
                row["astc_bpp_b"].append(enough_b["chain_bpp"])
                row["ratio_b"].append(enough_b["chain_bpp"] / ours["bpp"])
                row["over_b"].append(enough_b["psnr"][0] - ours["psnr_all"])
                row["ratio_line_b"].append(frontier_bpp(all_mixes, ours["psnr_all"]) / ours["bpp"])
                row["above_b"].append(sum(o["psnr_all"] > a for o, a in zip(ours["mips"], eq_b["psnr"])))
                row["mix_b"].append("%s: %s" % (enough_b["layout"], " ".join(enough_b["mix"])))
            row["view_gain"].append(view["big"]["psnr_all"] - [v for k, v in view.items() if k.startswith("astc")][0]["psnr_all"])
        rows.append(row)
    n = len(seeds)
    out = ["# Headline table: codec A with a full mip chain (decay 2) against ASTC with a full mip chain, 2048, eight materials", "",
           "Ours: one 64,64 decoder, 8 latent channels, %.2f bpp for the whole chain, seeds %s. Chain bpp = all bits of all levels / texels of level 0." % (
               rows[0]["bpp"], ", ".join(str(s) for s in seeds)),
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files, normals renormalized at load. All-channel PSNR, full chain.",
           "ASTC is given %s: encoded with astcenc -thorough (measured rows), with -exhaustive (all 216 block-size mixes of the three-texture layout, P13.5)%s." % (
               "three times" if layouts else "twice", ", and with -exhaustive over the five texture layouts of P18 (`results/figures/astc_layouts_table.md`)" if layouts else ""),
           "View = a ground plane in perspective with trilinear filtering, one camera, ASTC -thorough (scripts/render_plane_trilinear.py).", "",
           "| material | our level 0 dB, mean of %d seeds (runs) | level 0 over ASTC at equal chain memory: thorough, exhaustive | memory ratio at equal level-0 quality, per seed: thorough | the same: exhaustive | levels 0 to 5 above ASTC, per seed: thorough; exhaustive | filtered view over ASTC |" % n,
           "|" + "---|" * 7]
    for r in rows:
        out.append("| %s | %.2f (%s) | %+.2f, %+.2f | %s | %s | %s; %s | %+.2f |" % (
            r["material"], mean(r["level0"]), ", ".join(r["runs"]), mean(r["gain_t"]), mean(r["gain_e"]),
            ", ".join("%.2fx" % v for v in r["ratio_t"]), ", ".join("%.2fx" % v for v in r["ratio_e"]),
            ", ".join(str(v) for v in r["above_t"]), ", ".join(str(v) for v in r["above_e"]), mean(r["view_gain"])))
    if layouts:
        out += ["", "## Against the best ASTC layout (-exhaustive, five layouts)", "",
                "| material | level 0 over ASTC at equal chain memory | memory ratio at equal level-0 quality, per seed | ASTC's cheapest mix that reaches our quality (seed 0) | it is above ours by | the ratio on a line | levels 0 to 5 above ASTC, per seed |",
                "|" + "---|" * 7]
        for r in rows:
            out.append("| %s | %+.2f | %s | %s | %+.2f dB | %.2fx | %s |" % (
                r["material"], mean(r["gain_b"]), ", ".join("%.2fx" % v for v in r["ratio_b"]), r["mix_b"][0], mean(r["over_b"]),
                mean(r["ratio_line_b"]), ", ".join(str(v) for v in r["above_b"])))
    rt, re_ = [mean(r["ratio_t"]) for r in rows], [mean(r["ratio_e"]) for r in rows]
    gt, ge, gv = [mean(r["gain_t"]) for r in rows], [mean(r["gain_e"]) for r in rows], [mean(r["view_gain"]) for r in rows]
    h = rows[0]
    best_lines = []
    if layouts:
        rb, gb, rl = [mean(r["ratio_b"]) for r in rows], [mean(r["gain_b"]) for r in rows], [mean(r["ratio_line_b"]) for r in rows]
        best_lines = ["Against the best ASTC layout (-exhaustive, five layouts), seed means over the %d materials:" % len(rows),
                      "- memory ratio at equal level-0 quality: %.2fx to %.2fx, median %.2fx, mean %.2fx" % (min(rb), max(rb), med(rb), mean(rb)),
                      "- the same on a line between ASTC mixes: %.2fx to %.2fx, median %.2fx, mean %.2fx" % (min(rl), max(rl), med(rl), mean(rl)),
                      "- level 0 at equal chain memory: %+.2f to %+.2f dB, median %+.2f, mean %+.2f" % (min(gb), max(gb), med(gb), mean(gb)),
                      "- levels 0 to 5 above ASTC, all seeds: %d of %d" % (sum(sum(r["above_b"]) for r in rows), 6 * n * len(rows)),
                      "- hutong wall: ASTC needs %.2f bpp for our level-0 quality" % mean(h["astc_bpp_b"]), ""]
    out += ["", "## Summary (seed means, then the range and the median over the eight materials)", "",
            "| | against ASTC -thorough | against ASTC -exhaustive |", "|---|---|---|",
            "| memory ratio at equal level-0 quality | %.2fx to %.2fx, median %.2fx | %.2fx to %.2fx, median %.2fx |" % (
                min(rt), max(rt), med(rt), min(re_), max(re_), med(re_)),
            "| level 0 at equal chain memory | %+.2f to %+.2f dB, median %+.2f | %+.2f to %+.2f dB, median %+.2f |" % (
                min(gt), max(gt), med(gt), min(ge), max(ge), med(ge)),
            "| levels 0 to 5 above ASTC, all seeds | %d of %d | %d of %d |" % (
                sum(sum(r["above_t"]) for r in rows), 6 * n * len(rows), sum(sum(r["above_e"]) for r in rows), 6 * n * len(rows)),
            "| filtered view | %+.2f to %+.2f dB, median %+.2f | not rendered |" % (min(gv), max(gv), med(gv)), "",
            *best_lines,
            "Hutong wall: our chain is %.2f bpp; ASTC needs %.2f bpp (-thorough) or %.2f bpp (-exhaustive) for the same level-0 quality (seed means)." % (
                h["bpp"], mean(h["astc_bpp_t"]), mean(h["astc_bpp_e"])),
            "Largest seed spread of our level 0: %.2f dB." % max(max(r["level0"]) - min(r["level0"]) for r in rows),
            "The earlier recipe (decay 4) is in `results/figures/mip_table.md`; both recipes side by side over seeds in `results/figures/chain_seeds_table.md`."]
    open("results/figures/headline_table.md", "w").write("\n".join(out) + "\n")
    json.dump({"seeds": seeds, "rows": rows}, open("results/headline_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
