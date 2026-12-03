"""The headline figure: the memory each codec needs for the same level-0 quality, one row per material.

Usage: scripts/plot_headline.py [--out results/figures/headline.png]
Reads results/headline_report.json (scripts/headline_report.py) and results/rtxntc_report.json (scripts/rtxntc_report.py).
It reads no run record itself, so the figure always agrees with the two tables.

x = bits per pixel of the full mip chain. Codec A is a fixed 4.57. ASTC -exhaustive is the cheapest mix of block sizes, over
the five texture layouts of P18, that reaches codec A's level-0 PSNR (mean of the seeds). RTXNTC is the rate that reaches it on a straight line between two
measured rates (one seed). The number at the end of each row is ASTC memory / codec A memory.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

# One hue per codec, the same in every figure. The marker shape repeats the identity for readers who cannot use the hue.
OURS = {"color": "#257de0", "marker": "o", "label": "Greybrick (codec A)"}
RTXNTC = {"color": "#f47230", "marker": "D", "label": "RTXNTC 0.10.1"}
ASTC = {"color": "#00b894", "marker": "s", "label": "ASTC -exhaustive"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"hutong_wall": "Hutong wall", "standin_bricks": "Bricks059", "acg_woodfloor051": "WoodFloor051"}
CASE = {}
mean = lambda v: sum(v) / len(v)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def name_of(material):
    """The ambientCG asset id with its own capitals where the selection file has it."""
    if not CASE and os.path.exists("textures/bench30/selection.json"):
        sel = json.load(open("textures/bench30/selection.json"))
        CASE.update({"acg_" + i.lower(): i for i in sel["picks"] + sel["reserves"]})
    return NAMES.get(material) or CASE.get(material) or material.replace("acg_", "").capitalize()


def rows():
    """One dict per material: codec A bpp, ASTC bpp and RTXNTC bpp for codec A's level-0 quality. Largest ASTC ratio first."""
    ntc = {r["material"]: r for r in json.load(open("results/rtxntc_report.json"))["rows"]}
    out = []
    for r in json.load(open("results/headline_report.json"))["rows"]:
        best = bool(r.get("ratio_b"))                       # the best of the five ASTC layouts, when the report has it
        out.append({"name": name_of(r["material"]), "ours": r["bpp"], "astc": mean(r["astc_bpp_b" if best else "astc_bpp_e"]),
                    "ratio": mean(r["ratio_b" if best else "ratio_e"]), "rtxntc": ntc[r["material"]]["need_bpp"] if r["material"] in ntc else None})
    return sorted(out, key=lambda r: r["ratio"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/figures/headline.png")
    args = p.parse_args()
    data = rows()
    ratios = [r["ratio"] for r in data]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(9.6, 0.5 * len(data) + 2.3), dpi=200)
    right = max(r["astc"] for r in data)
    for y, r in enumerate(data):
        ax.plot([r["ours"], r["astc"]], [y, y], color=AXIS, lw=1, zorder=1, solid_capstyle="round")
        ax.text(r["astc"] + 0.3, y, "%.2fx" % r["ratio"], va="center", ha="left", fontsize=10, color=INK)
    for style, key in ((ASTC, "astc"), (RTXNTC, "rtxntc"), (OURS, "ours")):
        pts = [(r[key], y) for y, r in enumerate(data) if r[key] is not None]
        ax.scatter([x for x, _ in pts], [y for _, y in pts], s=70, color=style["color"], marker=style["marker"],
                   edgecolors="white", linewidths=1.5, zorder=3, label=style["label"])
    ax.set_yticks(range(len(data)), [r["name"] for r in data], fontsize=10.5)
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.set_xlim(0, right + 1.6)
    ax.set_xlabel("bits per pixel of the full mip chain, for the level-0 quality of Greybrick (less is better)", fontsize=9.5)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(s["label"]) for s in (OURS, RTXNTC, ASTC)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(0.012, 0.9),
               ncol=3, frameon=False, fontsize=10, handletextpad=0.3, columnspacing=1.6, labelcolor=INK2)
    fig.text(0.02, 0.955, "Memory for the same quality: ASTC needs %.2fx to %.2fx the memory of Greybrick, median %.2fx"
             % (min(ratios), max(ratios), med(ratios)), fontsize=12.5, fontweight="bold", va="center")
    fig.text(0.02, 0.025, "%d PBR materials at 2048x2048 (color, normal, roughness, AO). The number in each row is ASTC memory / Greybrick memory. "
             "ASTC: the best of five texture layouts.\nRTXNTC: one seed, FP8 weights; its rate for this quality is on a straight line "
             "between two measured rates. Tables: results/figures/headline_table.md, rtxntc_table.md." % len(data), fontsize=8, color=INK2, va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.845, bottom=0.2)
    fig.savefig(args.out, facecolor="white")
    print("wrote %s: %d materials, ASTC ratio %.2fx to %.2fx, median %.2fx" % (args.out, len(data), min(ratios), max(ratios), med(ratios)))


if __name__ == "__main__":
    main()
