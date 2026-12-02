"""Load a material (color, normal, roughness, AO) from its material.json manifest.

Everything downstream works on one uint8 array of shape (H, W, 8):
channels 0-2 color (sRGB encoded), 3-5 normal, 6 roughness, 7 AO.
We keep the 8-bit values because that is what a game ships and what PSNR is measured on.
"""
import json
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # the 8K sources are larger than Pillow's default safety limit

MAP_ORDER = ["color", "normal", "roughness", "ao"]
SLICES = {"color": slice(0, 3), "normal": slice(3, 6), "roughness": slice(6, 7), "ao": slice(7, 8)}


def renormalize_u8(normal_u8):
    """Decode an 8-bit normal to vectors, scale each to length 1, encode back to 8 bits.

    Needed after any resize: averaging unit vectors gives vectors shorter than 1.
    """
    n = normal_u8.astype(np.float64) / 255.0 * 2.0 - 1.0
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    return np.clip(np.round((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def load_map(path, channels, size=None):
    """Read one map as uint8 (H, W, channels). Optional Lanczos resize to size x size."""
    im = Image.open(path)
    im = im.convert("RGB" if channels == 3 else "L")
    if size is not None and im.size != (size, size):
        # Resize acts on the stored values. For color that means sRGB space,
        # the same choice the script that made the 2K maps used.
        im = im.resize((size, size), Image.LANCZOS)
    a = np.asarray(im, dtype=np.uint8)
    return a.reshape(a.shape[0], a.shape[1], channels)


def load_material(manifest_path, size=None):
    """Return (uint8 array (H, W, 8), manifest dict)."""
    with open(manifest_path) as f:
        manifest = json.load(f)
    folder = os.path.dirname(manifest_path)
    maps = []
    for name in MAP_ORDER:
        entry = manifest["maps"][name]
        a = load_map(os.path.join(folder, entry["file"]), entry["channels"], size)
        # Renormalize after a resize, or when the manifest says the shipped file is not unit length.
        if name == "normal" and (size is not None or entry.get("renormalize")):
            a = renormalize_u8(a)
        maps.append(a)
    return np.concatenate(maps, axis=-1), manifest


def material_tag(manifest_path):
    """Short name used in logs: the folder that holds the manifest."""
    return os.path.basename(os.path.dirname(os.path.abspath(manifest_path)))
