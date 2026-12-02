"""Zoomed crops: original vs compressed, color row and normal row."""
import argparse
import os
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.data import load_material  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # the full-size PNGs exceed Pillow's default safety limit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--material", default="textures/hutong_wall/material.json")
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--column", action="append", default=[], help="LABEL=PATH or LABEL=DIR:CBLOCK:NBLOCK")
    p.add_argument("--crop", default="900,700,128", help="X,Y,SIZE in texels")
    p.add_argument("--out", default="results/figures/crops.png")
    p.add_argument("--title", default="")
    return p.parse_args()


def load_png(path):
    return np.asarray(Image.open(path).convert("RGB"))


def load_column(spec):
    """Return an (H, W, 6) uint8 array: color then normal, the only channels we show."""
    if spec.endswith(".npy"):
        return np.load(spec)[..., :6]
    folder, color_block, normal_block = spec.rsplit(":", 2)
    color = load_png(f"{folder}/color_{color_block}_dec.png")
    normal = load_png(f"{folder}/normal_{normal_block}_dec.png")
    return np.concatenate([color, normal], axis=2)


def crop(arr, x, y, size):
    if y + size > arr.shape[0] or x + size > arr.shape[1]:
        sys.exit(f"crop {x},{y},{size} does not fit in an image of shape {arr.shape}")
    return arr[y:y + size, x:x + size]


def draw_panel(ax, img):
    # NEAREST keeps every texel a hard square, so blur from compression is not hidden by smoothing
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    args = parse_args()
    x, y, size = (int(v) for v in args.crop.split(","))
    reference = load_material(args.material, args.size)[0]
    panels = [("original", reference[..., :6])]
    for spec in args.column:
        label, path = spec.split("=", 1)
        panels.append((label.replace("\\n", "\n"), load_column(path)))

    fig, axes = plt.subplots(2, len(panels), figsize=(2.6 * len(panels), 5.6), squeeze=False)
    for col, (label, arr) in enumerate(panels):
        piece = crop(arr, x, y, size)
        draw_panel(axes[0][col], piece[..., :3])
        draw_panel(axes[1][col], piece[..., 3:6])
        axes[0][col].set_title(label, fontsize=8)
    axes[0][0].set_ylabel("color")
    axes[1][0].set_ylabel("normal")
    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
