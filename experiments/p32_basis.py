"""P32: Basis Universal (XUASTC LDR, supercompressed ASTC) on the textures and layouts of the ASTC test (P18). CPU only.

Why: codec A needs about 2.6 times less memory than ASTC for the same quality. For the size of a DOWNLOAD, plain ASTC is
not the real alternative: Basis Universal stores ASTC blocks with entropy coding and an optional lossy step (a DCT of
the weight grids), and unpacks them to standard ASTC on the device. Nothing in this repo had measured it.

Usage: p32_basis.py MATERIAL ...      folder names under textures/
Env:   EFFORT (default 6)             basisu -effort, 0 to 10. On two development textures effort 6 gave up to 0.5 dB more
                                      than effort 3 for 2% more bits; effort 9 gave 0.1 to 0.3 dB more and took 4 times as long.
       PART                           a tag: records go to results/basis_runs_<PART>.jsonl with ids b<PART>-..., so that
                                      several processes can run at the same time, each on its own materials
       QUALITIES (default "0 75 50")  0 = no -quality option (the ASTC blocks are stored without loss); a number is
                                          basisu -quality (lossy weight grid DCT with lossy supercompression)

For each texture of P18 (the same nine, so the same five layouts), each of the six square block sizes and each quality:
  1. Each mip level 0 to 5 of the reference chain is a PNG. basisu encodes it as XUASTC LDR with the arithmetic profile
     (-xuastc_arith: its smallest files), sRGB profile for a texture with color, linear for the others.
  2. basisu -unpack transcodes the .ktx2 to a standard .astc file: what a device with ASTC support loads.
  3. astcenc (the decoder of every ASTC number in the repo) decodes that file. The errors of each map are computed as
     in experiments/p18_astc_layouts.py, on 8-bit values, with Z rebuilt for a two-channel normal.
Two textures of P18 use astcenc's own channel modes (normal: -normal; packed_la: swizzles). Here their images are
built directly as luminance + alpha (X or AO in R, G and B; Y or roughness in A), which is the same data layout.

One record per (material, texture, block, quality, effort) goes to results/basis_runs.jsonl (or the file of PART):
  bits        per level: the size of the .ktx2 file of that level, header included (what is downloaded)
  astc_bits   per level: the size of the transcoded ASTC data (what the GPU holds)
  mse         per map and level
The files of the six levels are separate, so six file headers are counted where one .ktx2 with a mip chain has one.
That is about 0.2% of a 2048 texture, against Basis.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p18_astc_layouts import BLOCKS, LEVELS, with_z  # noqa: E402

from ntc import metrics  # noqa: E402
from ntc.astc import ASTCENC, HEADER_BYTES  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import get_material  # noqa: E402

PART = os.environ.get("PART", "")
OUT = "results/basis_runs%s.jsonl" % ("_" + PART if PART else "")
BASISU = shutil.which("basisu")
EFFORT = int(os.environ.get("EFFORT", "6"))
QUALITIES = [int(q) for q in os.environ.get("QUALITIES", "0 75 50").split()]
FORMAT_CODE = {"4x4": 10, "5x5": 29, "6x6": 31, "8x8": 36, "10x10": 38, "12x12": 40}   # basisu -format_only: ASTC LDR of that block size
la = lambda a, b: np.stack([a, a, a, b], -1)  # noqa: E731  luminance + alpha

# name: (image from the level, True for the sRGB profile, map errors from the level and the decoded RGBA)
TEXTURES = {
    "color": (lambda m: m[..., 0:3], True, lambda m, d: {"color": metrics.mse(m[..., 0:3], d[..., :3])}),
    "normal": (lambda m: la(m[..., 3], m[..., 4]), False,
               lambda m, d: {"normal": metrics.mse(m[..., 3:6], with_z(np.stack([d[..., 0], d[..., 3]], -1)))}),
    "packed_rg0": (lambda m: np.stack([m[..., 7], m[..., 6], np.zeros_like(m[..., 6])], -1), False,
                   lambda m, d: {"ao": metrics.mse(m[..., 7], d[..., 0]), "roughness": metrics.mse(m[..., 6], d[..., 1])}),
    "packed_la": (lambda m: la(m[..., 7], m[..., 6]), False,
                  lambda m, d: {"ao": metrics.mse(m[..., 7], d[..., 0]), "roughness": metrics.mse(m[..., 6], d[..., 3])}),
    "color_ao": (lambda m: np.concatenate([m[..., 0:3], m[..., 7:8]], -1), True,
                 lambda m, d: {"color": metrics.mse(m[..., 0:3], d[..., :3]), "ao": metrics.mse(m[..., 7], d[..., 3])}),
    "color_rough": (lambda m: np.concatenate([m[..., 0:3], m[..., 6:7]], -1), True,
                    lambda m, d: {"color": metrics.mse(m[..., 0:3], d[..., :3]), "roughness": metrics.mse(m[..., 6], d[..., 3])}),
    "nxy_rough": (lambda m: np.stack([m[..., 3], m[..., 4], m[..., 6]], -1), False,
                  lambda m, d: {"normal": metrics.mse(m[..., 3:6], with_z(d)), "roughness": metrics.mse(m[..., 6], d[..., 2])}),
    "nxy_ao": (lambda m: np.stack([m[..., 3], m[..., 4], m[..., 7]], -1), False,
               lambda m, d: {"normal": metrics.mse(m[..., 3:6], with_z(d)), "ao": metrics.mse(m[..., 7], d[..., 2])}),
    "nxy_rough_ao": (lambda m: np.stack([m[..., 3], m[..., 4], m[..., 6], m[..., 7]], -1), False,
                     lambda m, d: {"normal": metrics.mse(m[..., 3:6], with_z(d)), "roughness": metrics.mse(m[..., 6], d[..., 2]),
                                   "ao": metrics.mse(m[..., 7], d[..., 3])}),
}


def run(args, cwd=None):
    r = subprocess.run(args, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError("failed: " + " ".join(args) + "\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout


def roundtrip(img, block, quality, srgb, work):
    """Encode one image with basisu, transcode to ASTC, decode with astcenc. Returns (RGBA uint8, file bits, ASTC bits)."""
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    Image.fromarray(img).save(os.path.join(work, "src.png"))
    q = ["-quality", str(quality)] if quality else []
    run([BASISU, "-ldr_%si" % block, "-effort", str(EFFORT), "-xuastc_arith", "-srgb" if srgb else "-linear", "-no_stats"] + q
        + ["src.png", "-output_file", "t.ktx2"], cwd=work)
    run([BASISU, "-unpack", "-no_ktx", "-format_only", str(FORMAT_CODE[block]), "t.ktx2"], cwd=work)
    astc = [f for f in os.listdir(work) if f.endswith(".astc")]
    assert len(astc) == 1, "one .astc file expected, got %s" % astc
    run([ASTCENC, "-ds" if srgb else "-dl", os.path.join(work, astc[0]), os.path.join(work, "dec.png")])
    out = np.asarray(Image.open(os.path.join(work, "dec.png")).convert("RGBA"), dtype=np.uint8)
    # basisu writes the size of the whole blocks into the .astc header (2052 for 2048 at 6x6): the image is the top-left part
    assert out.shape[0] >= img.shape[0] and out.shape[1] >= img.shape[1] and out.shape[0] - img.shape[0] < 12
    out = out[:img.shape[0], :img.shape[1]]
    return out, os.path.getsize(os.path.join(work, "t.ktx2")) * 8, (os.path.getsize(os.path.join(work, astc[0])) - HEADER_BYTES) * 8


def main():
    if not BASISU:
        raise SystemExit("basisu is not on the PATH (Basis Universal 2.50: brew install basis_universal)")
    version = run([BASISU, "-version"]).splitlines()[0].strip()
    done = set()
    if os.path.exists(OUT):
        done = {(r["material"], r["texture"], r["block"], r["quality"], r["effort"]) for r in map(json.loads, open(OUT))}
    for material in sys.argv[1:]:
        todo = [(t, b, q) for t in TEXTURES for b in BLOCKS for q in QUALITIES if (material, t, b, q, EFFORT) not in done]
        if not todo:
            continue
        mips = build_mips(get_material("textures/%s/material.json" % material, None))
        size = mips[0].shape[0]
        for texture, block, quality in todo:
            image_of, srgb, errors = TEXTURES[texture]
            t0, bits, astc_bits, mse = time.time(), [], [], {}
            for k in range(LEVELS):
                d, b, a = roundtrip(image_of(mips[k]), block, quality, srgb, "runs_cache/basis_%s_%d" % (material, os.getpid()))
                bits.append(b)
                astc_bits.append(a)
                for name, v in errors(mips[k], d).items():
                    mse.setdefault(name, []).append(v)
            with open(OUT, "a", newline="\n") as f:
                n = sum(1 for _ in open(OUT))
                f.write(json.dumps({"run_id": "b%s%05d" % (PART + "-" if PART else "", n + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "basis_xuastc",
                                    "material": material, "resolution": size, "texture": texture, "block": block, "quality": quality,
                                    "effort": EFFORT, "tool": version, "profile": "xuastc_arith", "levels": LEVELS, "bits": bits,
                                    "astc_bits": astc_bits, "mse": mse, "seconds": time.time() - t0}) + "\n")
            print("%05d %-16s %-13s %-6s q%-3d %5.1f s  level 0: %.2f bpp of %.2f" % (
                n + 1, material, texture, block, quality, time.time() - t0, bits[0] / size ** 2, astc_bits[0] / size ** 2), flush=True)
        shutil.rmtree("runs_cache/basis_%s_%d" % (material, os.getpid()), ignore_errors=True)


if __name__ == "__main__":
    main()
