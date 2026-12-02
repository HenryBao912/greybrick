"""Print runs from results/runs.jsonl as a Markdown table. Usage: scripts/table.py PREFIX [PREFIX ...]

Docs are filled from this output, so every number in them traces to a run id.
"""
import json
import sys

COLS = [("run_id", "%s"), ("name", "%s"), ("resolution", "%d"), ("bpp", "%.3f"), ("psnr_all", "%.2f"),
        ("psnr_color", "%.2f"), ("psnr_normal", "%.2f"), ("psnr_roughness", "%.2f"), ("psnr_ao", "%.2f"),
        ("normal_angle_deg", "%.2f"), ("mlp_madds", "%s"), ("seconds", "%.0f")]


def main(prefixes):
    rows = [json.loads(line) for line in open("results/runs.jsonl")]
    rows = [r for r in rows if any(r["name"].startswith(p) for p in prefixes)]
    print("| " + " | ".join(c for c, _ in COLS) + " |")
    print("|" + "---|" * len(COLS))
    for r in rows:
        print("| " + " | ".join(fmt % r[c] if r.get(c) is not None else "" for c, fmt in COLS) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
