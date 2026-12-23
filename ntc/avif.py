"""The AVIF path of P42: 8-bit maps to planes, avifenc, avifdec, planes back to 8 bits.

The conversion between RGB and the planes is done here in float64 and rounded one time, so that no fast path of a library
adds an error. avifenc gets a y4m of the planes and gives a normal AVIF file with the color tags (CICP) of the planes.
Gray images become 4:0:0, color images 4:4:4. Full range in both directions. Tools: tools/avif (libavif 1.4.2).
"""
import os
import re
import subprocess
import tempfile
import time

import numpy as np

_TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "avif")
AVIFENC, AVIFDEC = os.path.join(_TOOLS, "avifenc"), os.path.join(_TOOLS, "avifdec")

# CICP matrix numbers: 0 identity, 1 BT.709, 6 BT.601 (both: Kr, Kb), 8 YCgCo.
_KRKB = {1: (0.2126, 0.0722), 6: (0.299, 0.114)}

# One quality for each distinct quantizer step: the lowest -q that gives that file. Measured (tests/test_avif.py measures
# it again): 0..100 gives 64 different files for tune psnr and ssim, the same groups for gray 8, gray 10 and color 10 bit.
# tune=iq maps -q to the steps in a different way (63 files for 0..99) and refuses -q 100 (lossless).
QUALITIES = [0, 1, 3, 4, 6, 8, 9, 11, 12, 14, 16, 17, 19, 20, 22, 24, 25, 27, 28, 30, 31, 33, 35, 36, 38, 39, 41, 43, 44, 46, 47, 49, 51,
    52, 54, 55, 57, 58, 60, 62, 63, 65, 66, 68, 70, 71, 73, 74, 76, 77, 79, 81, 82, 84, 85, 87, 89, 90, 92, 93, 95, 97, 98, 100]
QUALITIES_IQ = [0, 3, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 35, 37, 39, 40, 42, 44, 45, 47, 49, 50, 52, 54, 55, 56, 58,
    59, 60, 62, 63, 64, 66, 67, 68, 70, 71, 72, 74, 75, 76, 78, 79, 80, 82, 83, 84, 86, 87, 88, 90, 91, 92, 94, 95, 96, 98, 99]


def qualities(tune):
    return QUALITIES_IQ if tune == "iq" else QUALITIES


def rgb_to_planes(rgb_u8, matrix, depth):
    """uint8 (H, W, 3) to planes (H, W, 3) in the order Y, U, V; uint8 (H, W) or (H, W, 1) to one plane. Full range, uint16."""
    top = (1 << depth) - 1
    a = np.asarray(rgb_u8)
    assert a.dtype == np.uint8
    if a.ndim == 2 or a.shape[2] == 1:
        return np.round(a.reshape(a.shape[:2]).astype(np.float64) * top / 255.0).astype(np.uint16)
    r, g, b = (a[..., i].astype(np.float64) / 255.0 for i in range(3))
    if matrix == 0:
        y, u, v, half = g, b, r, 0
    else:
        half = 1 << (depth - 1)  # the zero of the two difference planes (H.273, full range)
        if matrix == 8:
            y, u, v = 0.5 * g + 0.25 * (r + b), 0.5 * g - 0.25 * (r + b), 0.5 * (r - b)  # Y, Cg, Co
        else:
            kr, kb = _KRKB[matrix]
            y = kr * r + (1 - kr - kb) * g + kb * b
            u, v = (b - y) / (2 * (1 - kb)), (r - y) / (2 * (1 - kr))
    out = np.stack([np.round(y * top), np.round(u * top) + half, np.round(v * top) + half], -1)
    return np.clip(out, 0, top).astype(np.uint16)


def planes_to_rgb(planes, matrix, depth):
    """The inverse: planes (H, W, 3) to uint8 (H, W, 3), one plane (H, W) to uint8 (H, W). Rounded one time."""
    top = (1 << depth) - 1
    p = np.asarray(planes).astype(np.float64)
    if p.ndim == 2:
        return np.clip(np.round(p * 255.0 / top), 0, 255).astype(np.uint8)
    half = 0 if matrix == 0 else 1 << (depth - 1)
    y, u, v = p[..., 0] / top, (p[..., 1] - half) / top, (p[..., 2] - half) / top
    if matrix == 0:
        r, g, b = v, y, u
    elif matrix == 8:
        g, t = y + u, y - u
        r, b = t + v, t - v
    else:
        kr, kb = _KRKB[matrix]
        r, b = y + 2 * (1 - kr) * v, y + 2 * (1 - kb) * u
        g = (y - kr * r - kb * b) / (1 - kr - kb)
    return np.clip(np.round(np.stack([r, g, b], -1) * 255.0), 0, 255).astype(np.uint8)


def y4m_bytes(planes, depth):
    """A one-frame y4m: (H, W) is Cmono, (H, W, 3) is C444; 10 bits as little-endian 16-bit words."""
    gray = planes.ndim == 2
    h, w = planes.shape[:2]
    tag = ("Cmono" if gray else "C444") + ("" if depth == 8 else ("10" if gray else "p10"))
    data = planes if gray else np.moveaxis(planes, -1, 0)
    head = "YUV4MPEG2 W%d H%d F25:1 Ip A1:1 %s XCOLORRANGE=FULL\nFRAME\n" % (w, h, tag)
    return head.encode() + np.ascontiguousarray(data).astype(np.uint8 if depth == 8 else "<u2").tobytes()


def read_y4m(path):
    """Returns (planes, depth) of a full-range 4:4:4 or 4:0:0 y4m with one frame, as avifdec writes it."""
    with open(path, "rb") as f:
        head, frame, data = f.readline().decode().split(), f.readline(), f.read()
    assert head[0] == "YUV4MPEG2" and frame.startswith(b"FRAME") and "XCOLORRANGE=FULL" in head, head
    tags = {t[0]: t[1:] for t in head[1:] if t[0] in "WHC"}
    w, h, c = int(tags["W"]), int(tags["H"]), tags["C"]
    kinds = {"mono": (1, 8), "mono10": (1, 10), "444": (3, 8), "444p10": (3, 10)}
    assert c in kinds, "y4m format %s" % c
    n, depth = kinds[c]
    a = np.frombuffer(data, np.uint8 if depth == 8 else "<u2")
    assert a.size == w * h * n, "y4m size"
    a = a.reshape(n, h, w).astype(np.uint16)
    return (a[0] if n == 1 else np.moveaxis(a, 0, -1)), depth


def _run(args, data=None):
    r = subprocess.run(args, input=data, capture_output=True)
    text = (r.stdout + r.stderr).decode(errors="replace")
    # A warning means that avifenc changed or dropped a setting: then the file is not the setting of the record.
    if r.returncode != 0 or "WARNING" in text or "not used" in text:
        raise RuntimeError("failed (%d): %s\n%s" % (r.returncode, " ".join(args), text[-2000:]))
    return text


def encode_timed(image_u8, path, quality, depth, speed, matrix=1, tune="psnr", extra=()):
    """As encode(), and returns (size in bytes, wall seconds of avifenc alone)."""
    planes = rgb_to_planes(image_u8, matrix, depth)
    gray = planes.ndim == 2
    # Gray data has no primaries, transfer or matrix (all "unspecified"; AVIF does not allow identity for 4:0:0).
    cicp = "2/2/2" if gray else "1/13/%d" % matrix
    args = [AVIFENC, "-j", "1", "--tilerowslog2", "0", "--tilecolslog2", "0", "-s", str(speed), "-q", str(quality), "--cicp", cicp,
            "-a", "tune=%s" % tune]
    for e in extra:
        args += ["-a", e]
    data = y4m_bytes(planes, depth)
    t0 = time.time()
    _run(args + ["--stdin", "-o", path], data)
    return os.path.getsize(path), time.time() - t0


def encode(image_u8, path, quality, depth, speed, matrix=1, tune="psnr", extra=()):
    """(H, W) or (H, W, 1) to gray 4:0:0, (H, W, 3) to color 4:4:4. Writes `path`, returns its size in bytes."""
    return encode_timed(image_u8, path, quality, depth, speed, matrix, tune, extra)[0]


def decode(path, matrix=None):
    """uint8 (H, W) for a gray file, (H, W, 3) for color. The matrix is the one in the file's color tag."""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(path))) as d:
        out = os.path.join(d, "d.y4m")
        info = _run([AVIFDEC, "-j", "1", path, out])
        planes, depth = read_y4m(out)
    assert re.search(r"Range\s*:\s*Full", info), "not a full-range file"
    found = re.search(r"Matrix Coeffs\.\s*:\s*(\d+)", info)
    matrix = int(found.group(1)) if found else matrix
    return planes_to_rgb(planes, matrix, depth)


def sse(a_u8, b_u8):
    """Exact sum of squared differences."""
    assert a_u8.shape == b_u8.shape and a_u8.dtype == np.uint8 and b_u8.dtype == np.uint8
    d = a_u8.astype(np.int64) - b_u8.astype(np.int64)
    return int(np.sum(d * d, dtype=np.int64))


def version():
    out = subprocess.run([AVIFENC, "--version"], capture_output=True, text=True).stdout
    return " ".join(out.split("\n")[0].split()) + " " + " ".join(out.strip().split("\n")[1:2])
