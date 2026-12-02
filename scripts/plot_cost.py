"""Decoder cost chart: PSNR vs MLP multiply-adds per texel at equal bpp."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

# Same palette as plot_rd.py so the two figures read as one set.
ASTC_COLOR = "#6b6b6b"
SERIES_COLORS = ["#2a6fdb", "#d95f02", "#1b9e77", "#a23b8f"]
DEFAULT_SERIES = ["ReLU=p2_7_relu_", "hard GELU=p2_7_hardgelu_"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--material", default="hutong_wall")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--series", action="append", default=[], help="LABEL=PREFIX")
    p.add_argument("--astc-db", type=float, default=None)
    p.add_argument("--astc-label", default="")
    p.add_argument("--out", default=None)
    p.add_argument("--title-note", default="")
    args = p.parse_args()
    if not args.series:
        args.series = DEFAULT_SERIES
    if args.out is None:
        args.out = f"results/figures/psnr_vs_madds_{args.material}_{args.resolution}.png"
    return args


def load_rows(path, material, resolution):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if (r["method"] == "ours" and r["material"] == material
                    and r["resolution"] == resolution):
                rows.append(r)
    return rows


def series_points(rows, prefix):
    """Last row in the file wins when a name repeats (a rerun replaces the old run)."""
    by_name = {}
    for r in rows:
        if r["name"].startswith(prefix):
            layout = "x".join(str(h) for h in r["config"]["hidden"])
            by_name[r["name"]] = (r["mlp_madds"], r["psnr_all"], layout)
    return sorted(by_name.values())


def draw_series(ax, rows, specs):
    for i, spec in enumerate(specs):
        label, prefix = spec.split("=", 1)
        pts = series_points(rows, prefix)
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        # An empty series still gets a legend entry, so a missing run is visible.
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=6,
                linewidth=2, color=color, label=label, zorder=3)
        # Only the first series is labeled: series share x positions, so labels would collide.
        if i == 0:
            for madds, psnr, layout in pts:
                ax.annotate(layout, (madds, psnr), fontsize=8, ha="center",
                            xytext=(0, -14), textcoords="offset points")


def draw_astc(ax, db, label):
    if db is not None:
        ax.axhline(db, color=ASTC_COLOR, linestyle="--", linewidth=1.5,
                   label=label or "ASTC", zorder=2)


def main():
    args = parse_args()
    rows = load_rows("results/runs.jsonl", args.material, args.resolution)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    draw_astc(ax, args.astc_db, args.astc_label)
    draw_series(ax, rows, args.series)
    ax.set_xscale("log")  # decoder cost spans orders of magnitude
    title = (f"{args.material} {args.resolution}x{args.resolution}, mip 0 only, "
             "decoder cost at equal bpp")
    ax.set_title(f"{title} {args.title_note}".strip())
    ax.set_xlabel("MLP multiply-adds per texel (log scale)")
    ax.set_ylabel("all-channel PSNR (dB)")
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
