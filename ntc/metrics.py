"""Evaluation code. Every method (ASTC, codec A, codec B) is scored by evaluate() below.

All inputs are uint8 arrays of shape (H, W, 8) in the order of ntc.data.SLICES.
PSNR is measured on the stored 8-bit values scaled to [0, 1].
"""
import math

import numpy as np

from ntc.data import SLICES


def mse(ref_u8, out_u8):
    d = (ref_u8.astype(np.float64) - out_u8.astype(np.float64)) / 255.0
    return float(np.mean(d * d))


def psnr_from_mse(m):
    """PSNR = 10 log10(peak^2 / MSE). Peak is 1 because values are in [0, 1]."""
    return float("inf") if m == 0 else 10.0 * math.log10(1.0 / m)


def psnr(ref_u8, out_u8):
    return psnr_from_mse(mse(ref_u8, out_u8))


def normal_angle_deg(ref_n_u8, out_n_u8):
    """Mean angle in degrees between the reference and decoded normal vectors."""
    a = ref_n_u8.astype(np.float64) / 255.0 * 2.0 - 1.0
    b = out_n_u8.astype(np.float64) / 255.0 * 2.0 - 1.0
    a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
    b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
    cos = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)).mean())


def evaluate(ref_u8, out_u8):
    """Per-map PSNR, all-channel PSNR and normal angular error."""
    assert ref_u8.shape == out_u8.shape and ref_u8.shape[-1] == 8
    assert ref_u8.dtype == np.uint8 and out_u8.dtype == np.uint8
    res = {}
    for name, sl in SLICES.items():
        res["psnr_" + name] = psnr(ref_u8[..., sl], out_u8[..., sl])
    # "All channels": one MSE over all 8 channels, each channel weighted equally.
    res["psnr_all"] = psnr(ref_u8, out_u8)
    res["normal_angle_deg"] = normal_angle_deg(ref_u8[..., SLICES["normal"]], out_u8[..., SLICES["normal"]])
    return res


def bpp(total_bits, height, width):
    """Bits per pixel for the whole material: every stored bit divided by the texel count."""
    return total_bits / float(height * width)


def to_u8(x):
    """Float array in [0, 1] (any overshoot is clamped) to the 8-bit values a texture stores."""
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
