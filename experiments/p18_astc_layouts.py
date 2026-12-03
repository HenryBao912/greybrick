"""P18: ASTC with other texture layouts than the one of P13.5, -exhaustive, levels 0 to 5. CPU only.

Usage: p18_astc_layouts.py [MATERIAL ...]      default: the eight headline materials (folder names under textures/)

P13.5 gave ASTC one layout: color, normal (astcenc normal mode), and a third texture with AO in R and roughness in G.
A practitioner has other standard choices, and some of them are better per bit. This script encodes every texture
below at the six square block sizes on mip levels 0 to 5:

  color          RGB, sRGB profile                         (as P13.5)
  normal         astcenc -normal: X and Y, Z rebuilt       (as P13.5)
  packed_rg0     AO in R, roughness in G, B zero           (as P13.5)
  packed_la      the same two maps as luminance + alpha
  color_ao       RGBA, sRGB profile, AO in alpha
  color_rough    RGBA, sRGB profile, roughness in alpha
  nxy_rough      normal X, normal Y, roughness (linear RGB); Z rebuilt from X and Y
  nxy_ao         normal X, normal Y, AO
  nxy_rough_ao   normal X, normal Y, roughness, AO (linear RGBA)

The textures of a layout are independent, so bits add and squared errors add. scripts/astc_layouts_report.py builds
every mix of block sizes of every layout from these records and applies the headline rules.

One record per (material, texture, block) goes to results/astc_layout_runs.jsonl: bits and the mean squared error of
each map it holds, per level. A (material, texture, block) that is already in the file is not encoded again.
The reference chain, the 8-bit scoring and the rebuilt Z are the same as for every other codec in the repo.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from ntc import metrics  # noqa: E402
from ntc.astc import ASTCENC, HEADER_BYTES  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import get_material  # noqa: E402

BLOCKS, LEVELS = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"], 6
EIGHT = ["hutong_wall", "acg_tiles101", "acg_ground054", "acg_woodfloor051", "acg_fabric061", "acg_rock035", "acg_bark012", "standin_bricks"]
OUT = "results/astc_layout_runs.jsonl"
QUALITY = "-exhaustive"


def rebuild_z(x_u8, y_u8):
    """Z of a unit normal from its 8-bit X and Y, back to 8 bits. What a shader does with a two-channel normal."""
    x = x_u8.astype(np.float64) / 255.0 * 2 - 1
    y = y_u8.astype(np.float64) / 255.0 * 2 - 1
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    return np.clip(np.round((z * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def with_z(d):
    return np.stack([d[..., 0], d[..., 1], rebuild_z(d[..., 0], d[..., 1])], -1)


# name: (image from the level, astcenc flags to encode, flags to decode, map errors from the level and the decoded RGBA)
TEXTURES = {
    "color": (lambda m: m[..., 0:3], ["-cs"], [], ["-ds"], [], lambda m, d: {"color": metrics.mse(m[..., 0:3], d[..., :3])}),
    "normal": (lambda m: m[..., 3:6], ["-cl"], ["-normal"], ["-dl"], ["-normal"], lambda m, d: {"normal": metrics.mse(m[..., 3:6], d[..., :3])}),
    "packed_rg0": (lambda m: np.stack([m[..., 7], m[..., 6], np.zeros_like(m[..., 6])], -1), ["-cl"], [], ["-dl"], [],
                   lambda m, d: {"ao": metrics.mse(m[..., 7], d[..., 0]), "roughness": metrics.mse(m[..., 6], d[..., 1])}),
    "packed_la": (lambda m: np.stack([m[..., 7], m[..., 6], np.zeros_like(m[..., 6])], -1), ["-cl"], ["-esw", "rrrg", "-ssw", "ra"],
                  ["-dl"], ["-dsw", "ra01"], lambda m, d: {"ao": metrics.mse(m[..., 7], d[..., 0]), "roughness": metrics.mse(m[..., 6], d[..., 1])}),
    "color_ao": (lambda m: np.concatenate([m[..., 0:3], m[..., 7:8]], -1), ["-cs"], [], ["-ds"], [],
                 lambda m, d: {"color": metrics.mse(m[..., 0:3], d[..., :3]), "ao": metrics.mse(m[..., 7], d[..., 3])}),
    "color_rough": (lambda m: np.concatenate([m[..., 0:3], m[..., 6:7]], -1), ["-cs"], [], ["-ds"], [],
                    lambda m, d: {"color": metrics.mse(m[..., 0:3], d[..., :3]), "roughness": metrics.mse(m[..., 6], d[..., 3])}),
    "nxy_rough": (lambda m: np.stack([m[..., 3], m[..., 4], m[..., 6]], -1), ["-cl"], [], ["-dl"], [],
                  lambda m, d: {"normal": metrics.mse(m[..., 3:6], with_z(d)), "roughness": metrics.mse(m[..., 6], d[..., 2])}),
    "nxy_ao": (lambda m: np.stack([m[..., 3], m[..., 4], m[..., 7]], -1), ["-cl"], [], ["-dl"], [],
               lambda m, d: {"normal": metrics.mse(m[..., 3:6], with_z(d)), "ao": metrics.mse(m[..., 7], d[..., 2])}),
    "nxy_rough_ao": (lambda m: np.stack([m[..., 3], m[..., 4], m[..., 6], m[..., 7]], -1), ["-cl"], [], ["-dl"], [],
                     lambda m, d: {"normal": metrics.mse(m[..., 3:6], with_z(d)), "roughness": metrics.mse(m[..., 6], d[..., 2]),
                                   "ao": metrics.mse(m[..., 7], d[..., 3])}),
}


def astcenc(args):
    r = subprocess.run([ASTCENC] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("astcenc failed: " + " ".join(args) + "\n" + r.stdout + r.stderr)


def roundtrip(img, block, texture, work):
    """Encode and decode one image. Returns (decoded uint8 RGBA, bits). The argument order is that of ntc/astc.py."""
    _, enc, enc_more, dec, dec_more, _ = TEXTURES[texture]
    os.makedirs(work, exist_ok=True)
    src, comp, out = (os.path.join(work, texture + e) for e in ("_src.png", "_" + block + ".astc", "_" + block + "_dec.png"))
    Image.fromarray(img).save(src)
    astcenc(enc + [src, comp, block, QUALITY] + enc_more)
    astcenc(dec + [comp, out] + dec_more)
    return np.asarray(Image.open(out).convert("RGBA"), dtype=np.uint8), (os.path.getsize(comp) - HEADER_BYTES) * 8


def main():
    done = set()
    if os.path.exists(OUT):
        done = {(r["material"], r["texture"], r["block"]) for r in map(json.loads, open(OUT))}
    for material in sys.argv[1:] or EIGHT:
        if all((material, t, b) in done for t in TEXTURES for b in BLOCKS):
            continue
        mips = build_mips(get_material("textures/%s/material.json" % material, None))
        size = mips[0].shape[0]
        for texture, spec in TEXTURES.items():
            for block in BLOCKS:
                if (material, texture, block) in done:
                    continue
                t0, bits, mse = time.time(), [], {}
                for k in range(LEVELS):
                    d, b = roundtrip(spec[0](mips[k]), block, texture, "runs_cache/astc_layouts_%s/level%d" % (material, k))
                    bits.append(b)
                    for name, v in spec[5](mips[k], d).items():
                        mse.setdefault(name, []).append(v)
                with open(OUT, "a", newline="\n") as f:
                    n = sum(1 for _ in open(OUT))
                    f.write(json.dumps({"run_id": "a%04d" % (n + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "astc_layout",
                                        "material": material, "resolution": size, "texture": texture, "block": block, "quality": QUALITY,
                                        "device": "cpu (astcenc %s)" % QUALITY, "levels": LEVELS, "bits": bits, "mse": mse,
                                        "seconds": time.time() - t0}) + "\n")
                print("a%04d %-16s %-13s %-6s %5.1f s  level 0: %s" % (
                    n + 1, material, texture, block, time.time() - t0, "  ".join("%s %.6f" % (k, v[0]) for k, v in mse.items())), flush=True)


if __name__ == "__main__":
    main()
