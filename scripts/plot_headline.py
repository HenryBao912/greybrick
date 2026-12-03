"""The headline figure: the memory each codec needs for the same level-0 quality, one row per material.

Usage: scripts/plot_headline.py [--out results/figures/headline.png]       the eight headline materials
       scripts/plot_headline.py --bench30 [--out results/figures/bench30.png]  the 30 benchmark materials
Reads results/headline_report.json (scripts/headline_report.py) and results/rtxntc_report.json (scripts/rtxntc_report.py),
or results/bench30_report.json (scripts/bench30_report.py) with --bench30.
It reads no run record itself, so the figure always agrees with the tables.

x = bits per pixel of the full mip chain. Codec A is a fixed 4.57. ASTC -exhaustive is the cheapest mix of block sizes, over
the five texture layouts of P18, that reaches codec A's level-0 PSNR (mean of the seeds). RTXNTC is the rate that reaches it on a straight line between two
measured rates (one seed). The number at the end of each row is ASTC memory / codec A memory.
RTXNTC is drawn with its INT8 weights (the better of its two sets) when the report has that scored decode, else with FP8.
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


def rows_bench30():
    """The same dicts from the 30-material benchmark. A bound (no ASTC mix reaches the quality) keeps its ">" in the label."""
    out = []
    for r in json.load(open("results/bench30_report.json"))["rows"]:
        a, n = r["a_astc"]["best"], r["vs"]["int8"]
        out.append({"name": r["asset"], "ours": r["a_bpp"], "astc": a["ratio"] * r["a_bpp"], "ratio": a["ratio"], "bound": a["bound"], "rtxntc": n["need_bpp"]})
    return sorted(out, key=lambda r: r["ratio"]), "INT8"


def rows():
    """One dict per material: codec A bpp, ASTC bpp and RTXNTC bpp for codec A's level-0 quality. Largest ASTC ratio first."""
    ntc = {r["material"]: r for r in json.load(open("results/rtxntc_report.json"))["rows"]}
    int8 = all(r.get("int8_scored") for r in ntc.values())
    ntc = {m: (r["int8_scored"] if int8 else r) for m, r in ntc.items()}
    out = []
    for r in json.load(open("results/headline_report.json"))["rows"]:
        best = bool(r.get("ratio_b"))                       # the best of the five ASTC layouts, when the report has it
        out.append({"name": name_of(r["material"]), "ours": r["bpp"], "astc": mean(r["astc_bpp_b" if best else "astc_bpp_e"]),
                    "ratio": mean(r["ratio_b" if best else "ratio_e"]), "rtxntc": ntc[r["material"]]["need_bpp"] if r["material"] in ntc else None})
    return sorted(out, key=lambda r: r["ratio"]), "INT8" if int8 else "FP8"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--bench30", action="store_true", help="the 30 benchmark materials in place of the eight headline materials")
    args = p.parse_args()
    out = args.out or ("results/figures/bench30.png" if args.bench30 else "results/figures/headline.png")
    data, weights = rows_bench30() if args.bench30 else rows()
    step = 0.36 if args.bench30 else 0.5
    ratios = [r["ratio"] for r in data]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(9.6, step * len(data) + 2.3), dpi=200)
    astc = sorted(r["astc"] for r in data)
    right = astc[-1]
    if len(astc) > 1 and astc[-1] > 1.5 * astc[-2]:        # one far point would press all other rows together: cut the axis and say so in the row
        right = astc[-2] * 1.12
    edge = right * 1.12 + 0.6
    for y, r in enumerate(data):
        label = ("over %.2fx" if r.get("bound") else "%.2fx") % r["ratio"]
        r["cut"] = r["astc"] > edge
        if r["cut"]:
            ax.plot([r["ours"], edge * 0.985], [y, y], color=AXIS, lw=1, zorder=1)
            ax.scatter([edge * 0.985], [y], s=70, color=ASTC["color"], marker=">", edgecolors="white", linewidths=1.5, zorder=3)
            ax.text(edge * 0.96, y, "%s, at %.1f bpp" % (label, r["astc"]), va="center", ha="right", fontsize=10, color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2}, zorder=2)
            continue
        ax.plot([r["ours"], r["astc"]], [y, y], color=AXIS, lw=1, zorder=1, solid_capstyle="round")
        ax.text(max(r["astc"], r["ours"]) + 0.012 * right + 0.2, y, label, va="center", ha="left", fontsize=10, color=INK)
    # RTXNTC is drawn last and smaller, so that it and Greybrick both show where they are at the same place.
    for style, key, size in ((ASTC, "astc", 70), (OURS, "ours", 70), (RTXNTC, "rtxntc", 48)):
        pts = [(r[key], y) for y, r in enumerate(data) if r[key] is not None and not (key == "astc" and r["cut"])]
        ax.scatter([x for x, _ in pts], [y for _, y in pts], s=size, color=style["color"], marker=style["marker"],
                   edgecolors="white", linewidths=1.5 if size == 70 else 1.2, zorder=3, label=style["label"])
    ax.set_yticks(range(len(data)), [r["name"] for r in data], fontsize=10.5)
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.set_xlim(0, edge)
    ax.set_xlabel("bits per pixel of the full mip chain, for the level-0 quality of Greybrick (less is better)", fontsize=9.5)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(s["label"]) for s in (OURS, RTXNTC, ASTC)]
    H = fig.get_figheight()                                # the title, legend and footer keep their distance in inches for any row count
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(0.012, 1 - 0.63 / H),
               ncol=3, frameon=False, fontsize=10, handletextpad=0.3, columnspacing=1.6, labelcolor=INK2)
    top = max(data, key=lambda r: r["ratio"])
    fig.text(0.02, 1 - 0.283 / H, "Memory for the same quality: ASTC needs %.2fx to %s%.2fx the memory of Greybrick, median %.2fx"
             % (min(ratios), "over " if top.get("bound") else "", max(ratios), med(ratios)), fontsize=12.5, fontweight="bold", va="center")
    ntc = [r["rtxntc"] / r["ours"] for r in data if r["rtxntc"] is not None]
    fig.text(0.02, 0.158 / H, "%d PBR materials at 2048x2048 (color, normal, roughness, AO). The number in each row is ASTC memory / Greybrick memory. "
             "ASTC: the best of five texture layouts.\nRTXNTC: one seed, %s weights, median %.2fx the memory of Greybrick; its rate for this quality is on a straight line "
             "between two measured rates.\nTables: results/figures/%s." % (len(data), weights, med(ntc), "bench30_table.md" if args.bench30 else "headline_table.md, rtxntc_table.md"),
             fontsize=8, color=INK2, va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=0.165 if args.bench30 else 0.135, right=0.985, top=1 - 0.977 / H, bottom=1.36 / H)
    fig.savefig(out, facecolor="white")
    print("wrote %s: %d materials, ASTC ratio %.2fx to %.2fx, median %.2fx" % (out, len(data), min(ratios), max(ratios), med(ratios)))


if __name__ == "__main__":
    main()
