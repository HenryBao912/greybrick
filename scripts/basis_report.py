"""P32: the download size of codec A against Basis Universal (XUASTC LDR) at the same quality.

Usage: scripts/basis_report.py             the 30 materials of the second held-out set, against v3, v3s and v2 of P29
       scripts/basis_report.py dev NAME..  the same code on development materials, against plain ASTC only. A test of
                                           this script and of the Basis settings; printed only.
Reads results/basis_runs*.jsonl (experiments/p32_basis.py), results/holdout2_report.json (the clean test of P29: the
chain bpp and the level PSNR of codec A per material) and results/astc_layout_runs.jsonl (plain ASTC, P28).

THE RULE, fixed on 7 Dec 2026 before the first Basis run on these 30 materials:
  - Basis gets what plain ASTC got in every table of this repo: for each material the best mix of the five texture
    layouts and of every setting of each texture. A setting is a block size (the six square ones) with a quality (no
    lossy step, or basisu -quality 75 or 50), at basisu -effort 6 with the arithmetic profile. Three textures have 18
    settings each, so a layout of three has 5,832 mixes. The mix is chosen per material with the result in view, which
    favors Basis; codec A has one recipe for every material.
  - The size of a mix is what is downloaded: the bits of its .ktx2 files on levels 0 to 5, and for the smaller levels
    the bits per texel of level 5. Divided by the texels of level 0, as the chain bpp of codec A.
  - Primary outcome, v3 against Basis: the download size of the cheapest Basis mix whose level-0 PSNR (all eight
    channels) reaches v3's, divided by v3's size. Over the 30: median, mean, and the count of materials where Basis
    needs more than 1.05 times v3's size, less than 0.95 times, and between (level). If no mix reaches v3's quality,
    the ratio is a lower bound from the largest mix.
    The words: "codec A is smaller" = the median is above 1.05 and more materials are above 1.05 than below 0.95;
    "Basis is smaller" = the median is below 0.95 and more materials are below 0.95 than above 1.05; "level" = the
    median is between 0.95 and 1.05; everything else is called mixed.
  - Second outcome: level-0 PSNR at equal download size: v3 minus the best Basis mix that is at most 1.01 times v3's
    size (median, mean, count above, below and level under 0.2 dB).
  - Also reported: the same two numbers for v3s and v2; plain ASTC (the best of 540 mixes) in the same form; how much
    smaller Basis makes an ASTC download (Basis size / plain ASTC size at v3's quality); and the GPU memory of the
    chosen Basis mix (its ASTC data) against v3's file, which is what each method holds in GPU memory when v3 is
    decoded per texel and Basis is unpacked to ASTC.
  - What it does not measure: codec A decoded on load must be stored in GPU memory in some format; then its GPU memory
    is that format's, not its file's. And PSNR is not a perceptual measure: the lossy step of Basis is tuned for a
    perceptual one.
The report runs when every record is there. Writes results/figures/basis_table.md and results/basis_report.json.
"""
import glob
import itertools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astc_layouts_report import BLOCKS, LAYOUTS, WEIGHT, mean, med, mixes_of, psnr  # noqa: E402

EFFORT, QUALITIES, LEVEL_BAND, CODECS = 6, (0, 75, 50), 0.05, ("v3", "v3s", "v2")
lines = lambda path: [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []  # noqa: E731


def chain(bits, size):
    """Bits of the whole chain from the bits of levels 0 to 5: the smaller levels at the bits per texel of level 5."""
    tail = sum((size >> k) ** 2 for k in range(6, int(math.log2(size)) + 1))
    return sum(bits) + bits[5] / float((size >> 5) ** 2) * tail


def basis_mixes(records, material):
    """Every mix of every layout: arrays of chain bpp (download), chain bpp of the ASTC data, level-0 PSNR; and labels."""
    down, gpu, quality, labels = [], [], [], []
    settings = [(b, q) for b in BLOCKS for q in QUALITIES]
    for layout, textures in LAYOUTS.items():
        parts = [[records.get((material, t, b, q)) for b, q in settings] for t in textures]
        if any(p is None for row in parts for p in row):
            return None
        size = parts[0][0]["resolution"]
        held = sorted(k for row in parts for k in row[0]["mse"])
        assert held == sorted(WEIGHT), (layout, held)
        # per texture and setting: the chain bits, the ASTC chain bits, and the weighted squared error of level 0
        d = [np.array([chain(p["bits"], size) for p in row]) for row in parts]
        g = [np.array([chain(p["astc_bits"], size) for p in row]) for row in parts]
        e = [np.array([sum(WEIGHT[k] * p["mse"][k][0] for k in p["mse"]) for p in row]) for row in parts]
        total = lambda arrays: sum(np.reshape(a, [-1 if i == n else 1 for i in range(len(arrays))]) for n, a in enumerate(arrays)).ravel()  # noqa: E731
        down.append(total(d) / size ** 2)
        gpu.append(total(g) / size ** 2)
        quality.append(np.array([psnr(x / 8.0) for x in total(e)]))
        labels += [(layout, combo) for combo in itertools.product(range(len(settings)), repeat=len(textures))]
    return np.concatenate(down), np.concatenate(gpu), np.concatenate(quality), labels, settings


def name_of(label, settings):
    layout, combo = label
    return "%s: %s" % (layout, " ".join("%s%s" % (settings[i][0], "" if not settings[i][1] else "q%d" % settings[i][1]) for i in combo))


def against(mixes, bpp, level0):
    """The two rules for one codec value (its chain bpp and level-0 PSNR) against the Basis mixes of the material."""
    down, gpu, quality, labels, settings = mixes
    reach = np.where(quality >= level0)[0]
    if len(reach):
        i = reach[np.argmin(down[reach])]
        need = {"ratio": float(down[i] / bpp), "bpp": float(down[i]), "gpu_bpp": float(gpu[i]), "psnr": float(quality[i]), "bound": False,
                "mix": name_of(labels[i], settings)}
    else:
        i = int(np.argmax(down))
        need = {"ratio": float(down[i] / bpp), "bpp": float(down[i]), "gpu_bpp": float(gpu[i]), "psnr": float(quality[i]), "bound": True,
                "mix": name_of(labels[i], settings)}
    fit = np.where(down <= bpp * 1.01)[0]
    equal = None
    if len(fit):
        j = fit[np.argmax(quality[fit])]
        equal = {"gain": float(level0 - quality[j]), "bpp": float(down[j]), "psnr": float(quality[j]), "mix": name_of(labels[j], settings)}
    return {"need": need, "equal": equal}


def astc_need(astc, bpp, level0):
    """Plain ASTC by the same two rules, from the mixes of scripts/astc_layouts_report.py (exact chain bpp)."""
    reach = [m for m in astc if m["psnr"][0] >= level0]
    best = min(reach, key=lambda m: m["chain_bpp"]) if reach else max(astc, key=lambda m: m["chain_bpp"])
    fit = [m for m in astc if m["chain_bpp"] <= bpp * 1.01]
    top = max(fit, key=lambda m: m["psnr"][0]) if fit else None
    return {"ratio": best["chain_bpp"] / bpp, "bpp": best["chain_bpp"], "bound": not reach, "gain": level0 - top["psnr"][0] if top else None}


def word(ratios):
    above, below = sum(r > 1 + LEVEL_BAND for r in ratios), sum(r < 1 - LEVEL_BAND for r in ratios)
    m = med(ratios)
    if m > 1 + LEVEL_BAND and above > below:
        return "codec A is smaller"
    if m < 1 - LEVEL_BAND and below > above:
        return "Basis is smaller"
    if 1 - LEVEL_BAND <= m <= 1 + LEVEL_BAND:
        return "level"
    return "mixed"


def load():
    basis = {(r["material"], r["texture"], r["block"], r["quality"]): r for path in sorted(glob.glob("results/basis_runs*.jsonl"))
             for r in lines(path) if r["effort"] == EFFORT}
    astc = {(r["material"], r["texture"], r["block"]): r for r in lines("results/astc_layout_runs.jsonl")}
    return basis, astc


def dev(materials):
    basis, astc = load()
    for material in materials:
        mixes = basis_mixes(basis, material)
        if mixes is None:
            print("%s: not every Basis record is there" % material)
            continue
        plain = mixes_of(astc, material)
        print("%s: %d Basis mixes, %d plain ASTC mixes. Basis download size against plain ASTC at the same level-0 PSNR:" % (material, len(mixes[0]), len(plain)))
        for target in (30, 33, 36, 39, 42, 45):
            a = astc_need(plain, 1.0, target)
            b = against(mixes, 1.0, target)["need"]
            if a["bound"] or b["bound"]:
                continue
            print("  %d dB: plain ASTC %.2f bpp, Basis %.2f bpp to download (%.2f of ASTC), %.2f bpp on the GPU  [%s]" % (
                target, a["bpp"], b["bpp"], b["bpp"] / a["bpp"], b["gpu_bpp"], b["mix"]))


def main():
    if sys.argv[1:2] == ["dev"]:
        dev(sys.argv[2:])
        return
    basis, astc = load()
    report = json.load(open("results/holdout2_report.json"))
    rows, gaps = [], []
    for r in report["rows"]:
        mixes = basis_mixes(basis, r["material"])
        if mixes is None:
            gaps.append(r["asset"])
            continue
        plain = mixes_of(astc, r["material"])
        row = {"asset": r["asset"], "kind": r["kind"]}
        for c in CODECS:
            bpp, level0 = r[c]["bpp"], r[c]["level"][0]
            row[c] = {"bpp": bpp, "level0": level0, "basis": against(mixes, bpp, level0), "astc": astc_need(plain, bpp, level0)}
        rows.append(row)
    if gaps:
        print("NOT COMPLETE: %d of %d materials have not every Basis record (%s ...). Nothing is written." % (len(gaps), len(report["rows"]), ", ".join(gaps[:4])))
        sys.exit(1)
    n = len(rows)
    out = ["# Download size: codec A against Basis Universal (XUASTC LDR) on the second held-out set", "",
           "Materials: the 30 picks of `textures/holdout2/selection.json`. Codec A: the records of the clean test of P29 (v3 and v3s "
           "with three seeds, v2 with one). Basis Universal %s, XUASTC LDR, arithmetic profile, effort %d; for each material the best "
           "mix of five layouts, six block sizes and three qualities per texture (no lossy step, -quality 75, -quality 50). Sizes are "
           "bits of the whole mip chain per texel of level 0. Quality is the all-channel PSNR of level 0. The rule: the docstring of "
           "`scripts/basis_report.py`, fixed before the first Basis run on these materials." % (
               next(iter(basis.values()))["tool"].split(" v")[-1], EFFORT), ""]
    summary = {}
    for c in CODECS:
        ratios = [r[c]["basis"]["need"]["ratio"] for r in rows]
        gains = [r[c]["basis"]["equal"]["gain"] for r in rows if r[c]["basis"]["equal"]]
        a_ratios = [r[c]["astc"]["ratio"] for r in rows]
        shrink = [r[c]["basis"]["need"]["bpp"] / r[c]["astc"]["bpp"] for r in rows]
        gpu = [r[c]["basis"]["need"]["gpu_bpp"] / r[c]["bpp"] for r in rows]
        s = {"ratio": [min(ratios), max(ratios), med(ratios), mean(ratios)], "above": sum(x > 1 + LEVEL_BAND for x in ratios),
             "below": sum(x < 1 - LEVEL_BAND for x in ratios), "bounds": sum(r[c]["basis"]["need"]["bound"] for r in rows), "word": word(ratios),
             "gain": [min(gains), max(gains), med(gains), mean(gains)] if gains else None, "gain_n": len(gains),
             "gain_above": sum(g >= 0.2 for g in gains), "gain_below": sum(g <= -0.2 for g in gains),
             "astc_ratio": [min(a_ratios), max(a_ratios), med(a_ratios), mean(a_ratios)],
             "basis_of_astc": [min(shrink), max(shrink), med(shrink), mean(shrink)], "gpu_ratio": [min(gpu), max(gpu), med(gpu), mean(gpu)]}
        s["level"] = n - s["above"] - s["below"]
        summary[c] = s
        head = "## %s (%.3f chain bpp)%s" % (c, mean([r[c]["bpp"] for r in rows]), ": the primary outcome" if c == "v3" else "")
        out += [head, "",
                "Download size of Basis for the level-0 quality of %s, divided by the size of %s:" % (c, c), "",
                "**%.2fx to %.2fx, median %.2fx, mean %.2fx. Basis needs more than 1.05x on %d materials, less than 0.95x on %d, between on %d (of %d). The word of the rule: %s.**%s" % (
                    s["ratio"][0], s["ratio"][1], s["ratio"][2], s["ratio"][3], s["above"], s["below"], s["level"], n, s["word"].upper(),
                    " %d of the ratios are lower bounds (no Basis mix reaches the quality)." % s["bounds"] if s["bounds"] else ""), ""]
        if gains:
            out += ["Level 0 at equal download size, %s minus Basis: %+.2f to %+.2f dB, median %+.2f, mean %+.2f; above on %d, below on %d, level on %d (of %d with a Basis mix of that size)." % (
                c, s["gain"][0], s["gain"][1], s["gain"][2], s["gain"][3], s["gain_above"], s["gain_below"], len(gains) - s["gain_above"] - s["gain_below"], len(gains)), ""]
        out += ["Plain ASTC needs %.2fx to %.2fx the size of %s (median %.2fx). Basis makes that download %.2f to %.2f times as large as plain ASTC (median %.2f)." % (
                    s["astc_ratio"][0], s["astc_ratio"][1], c, s["astc_ratio"][2], s["basis_of_astc"][0], s["basis_of_astc"][1], s["basis_of_astc"][2]),
                "GPU memory of that Basis mix, unpacked to ASTC, against the file of %s: %.2fx to %.2fx, median %.2fx." % (
                    c, s["gpu_ratio"][0], s["gpu_ratio"][1], s["gpu_ratio"][2]), ""]
    out += ["## Per material, against v3", "",
            "| material | kind | v3 level 0 | Basis size for that quality | Basis mix | plain ASTC size for that quality | v3 minus Basis at equal size |",
            "|---|---|---|---|---|---|---|"]
    for r in rows:
        b, a = r["v3"]["basis"], r["v3"]["astc"]
        out.append("| %s | %s | %.2f | %s%.2fx (%.2f bpp) | %s | %s%.2fx | %s |" % (
            r["asset"], r["kind"], r["v3"]["level0"], ">" if b["need"]["bound"] else "", b["need"]["ratio"], b["need"]["bpp"], b["need"]["mix"],
            ">" if a["bound"] else "", a["ratio"], "%+.2f dB" % b["equal"]["gain"] if b["equal"] else "no Basis mix is that small"))
    out += ["", "Not equal between the methods: Basis and ASTC get the best mix per material, codec A has one recipe. The six level files of "
            "Basis are separate, so six file headers are counted (about 0.2%). The quality is PSNR; the lossy step of Basis is made for a perceptual measure."]
    open("results/figures/basis_table.md", "w", newline="\n").write("\n".join(out) + "\n")
    json.dump({"order_of_stats": "min, max, median, mean", "summary": summary, "rows": rows}, open("results/basis_report.json", "w", newline="\n"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
