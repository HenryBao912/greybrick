"""Rate-distortion chart: our runs vs ASTC for one material and resolution."""
import argparse
import fnmatch
import json
import re

import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

# ASTC is the reference, so it gets neutral gray; our series get distinct hues.
ASTC_COLOR = "#6b6b6b"
SERIES_COLORS = ["#2a6fdb", "#d95f02", "#1b9e77", "#a23b8f"]
SAME_BLOCK = re.compile(r"^astc_(\d+x\d+)$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--material", default="hutong_wall")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--out", default=None)
    p.add_argument("--series", action="append", default=[], help="LABEL=PREFIX")
    p.add_argument("--max-bpp", type=float, default=12.5)
    p.add_argument("--title-note", default="")
    args = p.parse_args()
    if args.out is None:
        args.out = f"results/figures/rd_{args.material}_{args.resolution}.png"
    return args


def load_rows(path, material, resolution, max_bpp):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if (r["material"] == material and r["resolution"] == resolution
                    and r["bpp"] <= max_bpp):
                rows.append(r)
    return rows


def pareto_frontier(points):
    """points are (bpp, psnr). Keep a point only if it beats every cheaper one."""
    frontier = []
    best = float("-inf")
    for bpp, psnr in sorted(points):
        if psnr > best:
            frontier.append((bpp, psnr))
            best = psnr
    return frontier


def series_points(rows, prefix):
    """Last row in the file wins when a name repeats (a rerun replaces the old run).

    A prefix with a * in it is a shell-style pattern, for series whose names share a suffix.
    """
    pattern = prefix if "*" in prefix else prefix + "*"
    by_name = {}
    for r in rows:
        if r["method"] == "ours" and fnmatch.fnmatch(r["name"], pattern):
            by_name[r["name"]] = (r["bpp"], r["psnr_all"])
    return sorted(by_name.values())


def draw_astc(ax, rows):
    astc = [r for r in rows if r["method"] == "astc"]
    ax.scatter([r["bpp"] for r in astc], [r["psnr_all"] for r in astc],
               s=18, color=ASTC_COLOR, alpha=0.6, zorder=2)
    front = pareto_frontier([(r["bpp"], r["psnr_all"]) for r in astc])
    ax.plot(*zip(*front), color=ASTC_COLOR, linewidth=1.5, zorder=2,
            label="ASTC, best block size per texture")
    for r in astc:
        m = SAME_BLOCK.match(r["name"])
        if m:  # mixed-block names are too long to label readably
            ax.annotate(m.group(1), (r["bpp"], r["psnr_all"]), fontsize=8,
                        color=ASTC_COLOR, xytext=(-5, -11), ha="right",
                        textcoords="offset points")  # below-left clears the line and our points


def draw_series(ax, rows, specs):
    for i, spec in enumerate(specs):
        label, prefix = spec.split("=", 1)
        pts = series_points(rows, prefix)
        if pts:
            ax.plot(*zip(*pts), marker="o", markersize=6, linewidth=2,
                    color=SERIES_COLORS[i % len(SERIES_COLORS)], label=label, zorder=3)


def main():
    args = parse_args()
    rows = load_rows("results/runs.jsonl", args.material, args.resolution, args.max_bpp)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    draw_astc(ax, rows)
    draw_series(ax, rows, args.series)
    title = f"{args.material} {args.resolution}x{args.resolution}, mip 0 only"
    ax.set_title(f"{title} {args.title_note}".strip())
    ax.set_xlabel("total bits per pixel for the material (color + normal + roughness + AO)")
    ax.set_ylabel("all-channel PSNR (dB)")
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.legend(loc="lower right")  # data rises to the upper right, so this corner is empty
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
