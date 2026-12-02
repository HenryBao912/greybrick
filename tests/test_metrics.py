"""Checks on the evaluation code. Run: .venv/bin/python tests/test_metrics.py

If these fail, no number in the project can be trusted, so they run before any training.
"""
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import astc, metrics  # noqa: E402


def test_psnr_identity():
    a = np.random.default_rng(0).integers(0, 256, (64, 64, 8), dtype=np.uint8)
    assert metrics.psnr(a, a) == float("inf")
    assert metrics.evaluate(a, a)["normal_angle_deg"] < 1e-4


def test_psnr_constant_offset():
    # Every value off by 5 of 255: MSE = (5/255)^2, so PSNR = 20 log10(255/5) = 34.151 dB.
    a = np.full((32, 32, 8), 100, dtype=np.uint8)
    b = a + 5
    expected = 20.0 * math.log10(255.0 / 5.0)
    assert abs(metrics.psnr(a, b) - expected) < 1e-9
    assert abs(expected - 34.151) < 1e-3
    # All-channel PSNR averages MSE over channels, not PSNR. Offset on 1 of 8 channels:
    c = a.copy()
    c[..., 0] += 5
    expected_all = 10.0 * math.log10(1.0 / ((5.0 / 255.0) ** 2 / 8.0))
    assert abs(metrics.evaluate(a, c)["psnr_all"] - expected_all) < 1e-9


def test_normal_angle():
    # +Z against a normal tilted 45 degrees toward +X must read 45 degrees (within 8-bit rounding).
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    a[...] = (128, 128, 255)
    s = math.sin(math.radians(45))
    b = np.zeros((4, 4, 3), dtype=np.uint8)
    b[...] = metrics.to_u8(np.array([s * 0.5 + 0.5, 0.5, s * 0.5 + 0.5]))
    assert abs(metrics.normal_angle_deg(a, b) - 45.0) < 0.5


def test_astc_bits():
    # ASTC stores 128 bits per block whatever the block size.
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        _, bits = astc.roundtrip(img, "8x8", "linear", d, "t")
        assert bits == (256 // 8) ** 2 * 128
        assert metrics.bpp(bits, 256, 256) == 2.0
        # Size not a multiple of the block: blocks are rounded up. 100/6 -> 17 blocks per side.
        img = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
        _, bits = astc.roundtrip(img, "6x6", "linear", d, "u")
        assert bits == 17 * 17 * 128


def test_astc_normal_mode_rebuilds_z():
    # A smooth unit normal field must come back as XYZ (Z rebuilt by the decoder flag), nearly unchanged.
    y, x = np.mgrid[0:64, 0:64] / 63.0
    n = np.stack([0.4 * np.sin(6 * x), 0.4 * np.cos(5 * y), np.ones_like(x)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    n_u8 = metrics.to_u8(n * 0.5 + 0.5)
    with tempfile.TemporaryDirectory() as d:
        dec, _ = astc.roundtrip(n_u8, "4x4", "normal", d, "n")
    assert metrics.normal_angle_deg(n_u8, dec) < 1.0
    assert metrics.psnr(n_u8[..., 2:3], dec[..., 2:3]) > 35.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all evaluation tests passed")
