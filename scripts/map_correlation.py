"""How much of each map can a straight-line fit predict from the other maps?

A codec that stores the maps together can only save bits if the maps share information.
This gives one rough number per map: R^2 of a least-squares fit from the other maps' channels.
It is a lower bound on the shared information (an MLP can also use curved and spatial relations).
Usage: scripts/map_correlation.py MANIFEST SIZE [MANIFEST SIZE ...]
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.data import SLICES, load_material, material_tag  # noqa: E402


def high_pass(img, k=9):
    """Remove the local mean, because codecs spend most bits on fine detail, not on slow shading."""
    t = torch.from_numpy(img).permute(2, 0, 1)[None]
    blur = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(t, [k // 2] * 4, mode="reflect"), k, stride=1)
    return (t - blur)[0].permute(1, 2, 0).numpy()


def r_squared(x, y):
    """Fraction of the variance of y explained by a linear fit on x (with a constant term)."""
    x = np.concatenate([x, np.ones((len(x), 1), np.float32)], axis=1)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    return 1.0 - float((resid ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def analyse(manifest, size):
    mat = load_material(manifest, size)[0].astype(np.float32) / 255.0
    rng = np.random.default_rng(0)  # fixed seed: same pixels every time
    out = {}
    for label, img in (("raw", mat), ("detail", high_pass(mat))):
        flat = img.reshape(-1, 8)
        flat = flat[rng.choice(len(flat), 500_000, replace=False)]
        for name, sl in SLICES.items():
            others = np.delete(flat, np.r_[sl], axis=1)
            out[f"{label}_{name}"] = round(r_squared(others, flat[:, sl]), 4)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    result = {}
    for manifest, size in zip(args[0::2], args[1::2]):
        key = f"{material_tag(manifest)}_{size}"
        result[key] = analyse(manifest, int(size))
        print(key, result[key])
    json.dump(result, open("results/map_correlation.json", "w"), indent=1)
