"""Thin wrapper around the astcenc command line tool, plus the ASTC baseline for a material.

The baseline ships a material the way a mobile game does: three textures.
  color   : sRGB profile
  normal  : astcenc normal-map mode (stores X and Y, the shader rebuilds Z)
  packed  : linear, AO in R and roughness in G
"""
import os
import subprocess

import numpy as np
from PIL import Image

from ntc.data import SLICES

ASTCENC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "astcenc", "bin", "astcenc")
HEADER_BYTES = 16  # the .astc file header; the GPU never stores it, so it is not counted


def _run(args):
    r = subprocess.run([ASTCENC] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("astcenc failed: " + " ".join(args) + "\n" + r.stdout + r.stderr)


def encode(png_path, astc_path, block, mode, quality="-thorough"):
    """mode: 'srgb', 'linear' or 'normal'. block: a string such as '6x6'."""
    args = ["-cs" if mode == "srgb" else "-cl", png_path, astc_path, block, quality]
    if mode == "normal":
        args.append("-normal")
    _run(args)


def decode(astc_path, png_path, mode):
    args = ["-ds" if mode == "srgb" else "-dl", astc_path, png_path]
    if mode == "normal":
        args.append("-normal")  # output swizzle that rebuilds Z, so the PNG is a normal XYZ map again
    _run(args)


def astc_bits(astc_path):
    """Bits the GPU stores: file size without the 16-byte header. Always 128 bits per block."""
    return (os.path.getsize(astc_path) - HEADER_BYTES) * 8


def roundtrip(img_u8, block, mode, workdir, tag, quality="-thorough"):
    """Compress and decompress one uint8 image (H, W, 3 or 4). Returns (decoded uint8, bits).

    quality: astcenc's search effort. The early tables use -thorough; the headline and the RTXNTC tables use -exhaustive (P13.1, P13.5).
    """
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, tag + "_src.png")
    comp = os.path.join(workdir, tag + "_" + block + ".astc")
    dec = os.path.join(workdir, tag + "_" + block + "_dec.png")
    Image.fromarray(img_u8).save(src)
    encode(src, comp, block, mode, quality)
    decode(comp, dec, mode)
    channels = "RGBA" if img_u8.shape[-1] == 4 else "RGB"
    return np.asarray(Image.open(dec).convert(channels), dtype=np.uint8), astc_bits(comp)


def astc_material(mat_u8, blocks, workdir, quality="-thorough"):
    """ASTC baseline for a whole material.

    blocks: dict with keys 'color', 'normal', 'packed' giving the block size of each texture.
    Returns (decoded uint8 (H, W, 8), total bits, dict of bits per texture).
    """
    h, w, _ = mat_u8.shape
    color = mat_u8[..., SLICES["color"]]
    normal = mat_u8[..., SLICES["normal"]]
    packed = np.zeros((h, w, 3), dtype=np.uint8)  # R = AO, G = roughness, B unused
    packed[..., 0] = mat_u8[..., 7]
    packed[..., 1] = mat_u8[..., 6]

    c_dec, c_bits = roundtrip(color, blocks["color"], "srgb", workdir, "color", quality)
    n_dec, n_bits = roundtrip(normal, blocks["normal"], "normal", workdir, "normal", quality)
    p_dec, p_bits = roundtrip(packed, blocks["packed"], "linear", workdir, "packed", quality)

    out = np.concatenate([c_dec, n_dec, p_dec[..., 1:2], p_dec[..., 0:1]], axis=-1)
    bits = {"color": c_bits, "normal": n_bits, "packed": p_bits}
    return out, sum(bits.values()), bits
