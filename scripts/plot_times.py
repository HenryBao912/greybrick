"""Bar chart of compression time per configuration."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

BAR_COLOR = "#2a6fdb"  # one measure, one hue; the length carries the message


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bar", action="append", default=[], help="LABEL=RUN_NAME or LABEL=RUN_ID")
    p.add_argument("--out", default="results/figures/compression_time.png")
    p.add_argument("--title", default="")
    return p.parse_args()


def last_rows_by_name(path):
    """Last row wins when a name repeats, because a rerun replaces the old run."""
    by_name = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            by_name[row["name"]] = row
            by_name[row["run_id"]] = row  # a run id picks one row when a name repeats across materials
    return by_name


def collect_bars(specs, rows):
    bars = []
    for spec in specs:
        label, name = spec.split("=", 1)
        if name not in rows:
            print(f"run name not found in results/runs.jsonl, skipping bar: {name}")
            continue
        bars.append((label.replace("\\n", "\n"), rows[name]["seconds"]))
    return bars


def main():
    args = parse_args()
    bars = collect_bars(args.bar, last_rows_by_name("results/runs.jsonl"))
    if not bars:
        raise SystemExit("no bars to draw")
    labels = [b[0] for b in bars]
    seconds = [b[1] for b in bars]

    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.8 * len(bars)))
    ax.barh(labels, seconds, color=BAR_COLOR, height=0.55, zorder=3)
    ax.invert_yaxis()  # first --bar at the top, matching the order given
    for i, s in enumerate(seconds):
        ax.annotate(f"{s:g} s", (s, i), xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_xlim(0, max(seconds) * 1.15)  # headroom so the longest bar's label is not clipped
    ax.set_xlabel("seconds on this Mac (ours: alone on the GPU; ASTC: CPU)")
    ax.grid(axis="x", color="#dddddd", linewidth=0.6, zorder=0)
    if args.title:
        ax.set_title(args.title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
