"""A second quality metric for the 4 bpp rows: SSIM (结构相似性), written by hand.

PSNR counts every error the same. SSIM compares local mean, contrast and structure in a small
window, which is closer to what an eye notices. Standard settings: 11x11 Gaussian window with
sigma 1.5, K1 = 0.01, K2 = 0.03, values in [0, 1]. Computed per channel, then averaged per map.
Inputs are the decoded maps kept by the confirm runs and the decoded ASTC PNGs.
Output: results/ssim_check.json. 1.0 = identical.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.data import load_material  # noqa: E402
from plot_crops import load_column  # noqa: E402  (same loader as the crop figure: .npy or ASTC folder)

C1, C2 = 0.01 ** 2, 0.03 ** 2


def window():
    x = torch.arange(11, dtype=torch.float64) - 5
    g = torch.exp(-x ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a_u8, b_u8):
    """Mean SSIM over all channels of two (H, W, C) uint8 images."""
    a = torch.from_numpy(a_u8.astype(np.float64) / 255.0).permute(2, 0, 1)[:, None]
    b = torch.from_numpy(b_u8.astype(np.float64) / 255.0).permute(2, 0, 1)[:, None]
    w = window()
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    var_a = F.conv2d(a * a, w) - mu_a ** 2
    var_b = F.conv2d(b * b, w) - mu_b ** 2
    cov = F.conv2d(a * b, w) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (var_a + var_b + C2))
    return float(s.mean())


CASES = {
    "hutong_wall_2048": ("textures/hutong_wall/material.json", {
        "ASTC 4.17 bpp (r0130)": "runs_cache/astc_hutong_wall_2048:10x10:8x8",
        "A 64,64 4.03 bpp (r0458)": "results/decoded/hutong2k_quality_c8.npy",
        "A 16,16 4.00 bpp (r0470)": "results/decoded/hutong2k_mobile_c8.npy",
        "B 4.00 bpp (r0462)": "results/decoded/hutong2k_b_c8.npy"}),
    "standin_bricks_2048": ("textures/standin_bricks/material.json", {
        "ASTC 4.17 bpp (r0165)": "runs_cache/astc_standin_bricks_2048:10x10:8x8",
        "A 64,64 4.03 bpp (r0463)": "results/decoded/standin2k_quality_c8.npy",
        "A 16,16 4.00 bpp (r0471)": "results/decoded/standin2k_mobile_c8.npy",
        "B 4.00 bpp (r0474)": "results/decoded/standin2k_b_c8.npy"}),
}

if __name__ == "__main__":
    out = {}
    for key, (manifest, columns) in CASES.items():
        ref = load_material(manifest, None)[0][..., :6]
        out[key] = {}
        for label, spec in columns.items():
            img = load_column(spec)
            out[key][label] = {"ssim_color": round(ssim(ref[..., :3], img[..., :3]), 4),
                               "ssim_normal": round(ssim(ref[..., 3:6], img[..., 3:6]), 4)}
            print(key, label, out[key][label])
    json.dump(out, open("results/ssim_check.json", "w"), indent=1)
