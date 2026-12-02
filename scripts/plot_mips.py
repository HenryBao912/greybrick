"""PSNR per mip level, ours against the ASTC chain of equal memory: one small panel per material.

Reads results/mip_report.json (built by scripts/mip_report.py) and results/runs.jsonl.
Writes results/figures/mip_levels.png.
"""
import json

import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

ASTC_COLOR, OUR_COLOR = "#6b6b6b", "#2a6fdb"  # the same two colors as the rate-distortion charts


def main():
    runs = {}
    for line in open("results/runs.jsonl"):
        r = json.loads(line)
        runs[r["run_id"]] = r
    rows = json.load(open("results/mip_report.json"))
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True)
    for ax, row in zip(axes.ravel(), rows):
        ours, astc = runs[row["ours"]], runs[row["astc_same_bits"]]
        levels = [m["level"] for m in ours["mips"]]
        ax.plot(levels, [m["psnr_all"] for m in astc["mips"]], color=ASTC_COLOR, marker="o", markersize=4,
                linewidth=1.5, label="ASTC chain, %.2f bpp" % astc["bpp"])
        ax.plot(levels, [m["psnr_all"] for m in ours["mips"]], color=OUR_COLOR, marker="o", markersize=4,
                linewidth=1.5, label="codec A chain, %.2f bpp" % ours["bpp"])
        ax.set_title(row["material"].replace("acg_", "").replace("_", " "), fontsize=10, loc="left")
        ax.grid(color="#dddddd", linewidth=0.6)
        ax.set_xticks(levels)
    axes[0][0].legend(fontsize=8, loc="upper left")
    for ax in axes[1]:
        ax.set_xlabel("mip level (0 = 2048, 5 = 64)")
    for ax in axes[:, 0]:
        ax.set_ylabel("PSNR, all channels (dB)")
    fig.suptitle("Full mip chain at equal memory, 2048: PSNR on each level (each panel has its own dB scale)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("results/figures/mip_levels.png", dpi=150)


if __name__ == "__main__":
    main()
