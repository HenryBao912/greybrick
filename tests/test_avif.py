"""Tests of ntc/avif.py, the AVIF path of P42. Made-up data and one pilot material only, never one of the eight.

Run from the repo root: python tests/test_avif.py
"""
import hashlib
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from ntc import avif, metrics  # noqa: E402
from ntc.data import load_material  # noqa: E402

PILOT = "textures/acg_ground092b/material.json"
os.makedirs("runs_cache", exist_ok=True)


def made_up(rng, h=70, w=66):
    """Smooth ramps plus noise, with the extreme values in it; odd and non-square sizes are covered by the callers."""
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([x * 255 / (w - 1), y * 255 / (h - 1), (x + y) * 127 / (w + h)], -1) + rng.normal(0, 12, (h, w, 3))
    a = np.clip(np.round(a), 0, 255).astype(np.uint8)
    a[0, :8] = [[r, g, b] for r in (0, 255) for g in (0, 255) for b in (0, 255)]
    return a


def test_planes():
    a = np.random.default_rng(1).integers(0, 256, (256, 256, 3), np.uint8)
    for depth in (8, 10):
        g = np.arange(256, dtype=np.uint8).reshape(16, 16)
        assert np.array_equal(avif.planes_to_rgb(avif.rgb_to_planes(g, None, depth), None, depth), g)
        for matrix in (0, 1, 6, 8):
            back = avif.planes_to_rgb(avif.rgb_to_planes(a, matrix, depth), matrix, depth)
            p = metrics.psnr(a, back)
            print("  planes alone, random colors: matrix %d depth %2d  PSNR %.2f dB, largest step %d" % (matrix, depth, p, np.abs(a.astype(int) - back).max()))
            assert p > (48 if depth == 8 else 58) and (matrix != 0 or np.array_equal(a, back))


def test_lossless(d):
    a = made_up(np.random.default_rng(2), 71, 65)
    for depth in (8, 10):
        p = os.path.join(d, "g%d.avif" % depth)
        avif.encode(a[..., 0], p, 100, depth, 6)
        assert np.array_equal(avif.decode(p), a[..., 0]), "gray %d bit at quality 100 is not exact" % depth
    p = os.path.join(d, "c.avif")
    avif.encode(a, p, 100, 8, 6, matrix=0)
    assert np.array_equal(avif.decode(p), a), "8-bit identity color at quality 100 is not exact"
    print("  quality 100: gray 8 and 10 bit and 8-bit identity color come back with every value equal")


def test_pillow(d):
    """An independent reader opens each kind of file. A gray one is within 1 step of decode()."""
    a = made_up(np.random.default_rng(3))
    kinds = [("gray", a[..., 1], depth, None) for depth in (8, 10)] + [("color", a, depth, m) for depth in (8, 10) for m in (0, 1, 6, 8)]
    for name, img, depth, matrix in kinds:
        p = os.path.join(d, "p.avif")
        avif.encode(img, p, 85, depth, 6, matrix=matrix)
        ours = avif.decode(p)
        theirs = np.asarray(Image.open(p).convert("RGB"), np.uint8)
        theirs = theirs[..., 0] if name == "gray" else theirs
        diff = np.abs(ours.astype(int) - theirs.astype(int))
        print("  Pillow against decode(): %-5s depth %2d matrix %-4s largest step %d, mean %.3f; decode against the source %.2f dB" % (
            name, depth, matrix, diff.max(), diff.mean(), metrics.psnr(img, ours)))
        assert ours.shape == img.shape
        # Color: libavif's own conversion may round in another way; a wrong matrix or channel order would give large steps.
        assert diff.max() <= (1 if name == "gray" else 3)


def test_three_plane_tunes(d):
    a = made_up(np.random.default_rng(4))
    p = os.path.join(d, "t.avif")
    for tune in ("psnr", "ssim", "iq"):
        for img in (a, a[..., 0]):
            for depth in (8, 10):
                avif.encode(img, p, 60, depth, 4, tune=tune)
                assert avif.decode(p).shape == img.shape
    avif.encode(a, p, 60, 10, 4, extra=("enable-chroma-deltaq=1",))
    try:
        avif.encode(a, p, 60, 10, 4, extra=("no-such-option=1",))
    except RuntimeError:
        print("  every tune encodes; an unknown -a option fails")
    else:
        raise AssertionError("an unknown option did not fail")


def test_steps(d):
    """How many different files do the qualities give? The rule says 64 steps of the quantizer."""
    crop = load_material(PILOT)[0][768:1280, 768:1280]

    def steps(img, depth, tune):
        def one(q):
            p = os.path.join(d, "s%d.avif" % q)
            avif.encode(img, p, q, depth, 6, tune=tune)
            b = open(p, "rb").read()
            os.remove(p)
            return len(b), hashlib.md5(b).hexdigest()

        qs = range(100 if tune == "iq" else 101)
        with ThreadPoolExecutor(12) as pool:
            got = list(pool.map(one, qs))
        firsts = [q for q in qs if q == 0 or got[q][1] != got[q - 1][1]]
        assert len(firsts) == len({h for _, h in got}), "one file comes from two separate runs of qualities"
        print("  %-10s depth %2d tune %-4s: %d qualities give %d different sizes and %d different files" % (
            "gray" if img.ndim == 2 else "color", depth, tune, len(qs), len({n for n, _ in got}), len(firsts)))
        return firsts

    for img, depth in ((crop[..., 3], 8), (crop[..., 3], 10), (crop[..., 0:3], 10)):
        for tune in ("psnr", "ssim", "iq"):
            assert steps(img, depth, tune) == avif.qualities(tune), "ntc/avif.py has a different list of steps"


def main():
    print(avif.version())
    with tempfile.TemporaryDirectory(dir="runs_cache") as d:
        test_planes()
        test_lossless(d)
        test_pillow(d)
        test_three_plane_tunes(d)
        test_steps(d)
    print("all AVIF tests passed")


if __name__ == "__main__":
    main()
