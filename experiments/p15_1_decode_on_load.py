"""P15.1: decode on load. Decode our chain file once, re-encode every level to ASTC, measure the double compression.

Usage: p15_1_decode_on_load.py [MATERIAL...]      default: all eight (hutong2k, standin2k, tiles101, ...)
Env:   EFFORTS (default "-fastest,-fast,-thorough,-exhaustive")
For every material, source and effort: 18 ASTC encodes per level (3 textures x 6 block sizes), levels 0 to 5.
  source "ours"      = the headline chain file (decay 2, seed 0) decoded with its 64,64 decoder: the transcode
  source "original"  = the uncompressed reference: ASTC straight from the original (not run for -exhaustive: P13.5 has it)
The error is always measured against the uncompressed reference. The three textures are independent, so any of the
216 block-size mixes is the sum of three entries (bits add, squared errors add), as in P13.5.
One record per (material, source, effort) goes to results/runs.jsonl with the whole table of 18 entries per level:
bits, mean squared error per channel group, and astcenc's encode seconds. scripts/decode_on_load_report.py reads them.
Run it on an otherwise idle CPU: the encode seconds are part of the result.
"""
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from ntc import astc, metrics, mip_container  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import get_material, log_run  # noqa: E402

BLOCKS, LEVELS = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"], 6
KEYS = {"hutong2k": "hutong_wall", "standin2k": "standin_bricks", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035", "bark012": "acg_bark012"}
EFFORTS = os.environ.get("EFFORTS", "-fastest,-fast,-thorough,-exhaustive").split(",")


def roundtrip_timed(img_u8, block, mode, workdir, tag, effort):
    """As ntc.astc.roundtrip, but the encode call is timed on its own. Returns (decoded uint8, bits, encode seconds)."""
    os.makedirs(workdir, exist_ok=True)
    src, comp, dec = (os.path.join(workdir, tag + end) for end in ("_src.png", "_" + block + ".astc", "_" + block + "_dec.png"))
    Image.fromarray(img_u8).save(src)
    start = time.time()
    astc.encode(src, comp, block, mode, effort)            # includes reading the PNG and starting the process
    seconds = time.time() - start
    astc.decode(comp, dec, mode)
    return np.asarray(Image.open(dec).convert("RGB"), dtype=np.uint8), astc.astc_bits(comp), seconds


def encode_all(source_mips, ref_mips, work, effort):
    """table[level][texture][block] = {"bits", "mse" (per channel group, against the reference), "seconds"}."""
    table = []
    for k in range(LEVELS):
        src, ref = source_mips[k], ref_mips[k]
        packed = np.zeros(src.shape[:2] + (3,), np.uint8)
        packed[..., 0], packed[..., 1] = src[..., 7], src[..., 6]          # R = AO, G = roughness, as in ntc/astc.py
        level = {"color": {}, "normal": {}, "packed": {}}
        for b in BLOCKS:
            c, cb, cs = roundtrip_timed(src[..., 0:3], b, "srgb", work % k, "color", effort)
            n, nb, ns = roundtrip_timed(src[..., 3:6], b, "normal", work % k, "normal", effort)
            p, pb, ps = roundtrip_timed(packed, b, "linear", work % k, "packed", effort)
            level["color"][b] = {"bits": cb, "mse": [metrics.mse(ref[..., 0:3], c)], "seconds": cs}
            level["normal"][b] = {"bits": nb, "mse": [metrics.mse(ref[..., 3:6], n)], "seconds": ns}
            level["packed"][b] = {"bits": pb, "mse": [metrics.mse(ref[..., 6], p[..., 1]), metrics.mse(ref[..., 7], p[..., 0])], "seconds": ps}
        table.append(level)
    return table


for key in sys.argv[1:] or list(KEYS):
    material, folder = KEYS[key], "out/p12_6_chain_%s_d2" % key
    ref = build_mips(get_material("textures/%s/material.json" % material, None))
    model = mip_container.load(folder)
    start = time.time()
    ours = [model.decode_level(k) for k in range(LEVELS)]
    decode_seconds = time.time() - start                    # PyTorch on the CPU; the shader time is measured elsewhere
    direct_mse = [metrics.mse(ref[k], ours[k]) for k in range(LEVELS)]
    for effort in EFFORTS:
        for source, mips in (("ours", ours), ("original", ref)):
            if source == "original" and effort == "-exhaustive":
                continue                                    # results/astc_exhaustive_mixes.json (P13.5) already has it
            work = "runs_cache/p15_1_%s_%s%s/level%%d" % (material, source, effort)
            table = encode_all(mips, ref, work, effort)
            same = lambda b: sum(table[0][t][b]["seconds"] for t in table[0])  # noqa: E731
            rec = {"method": "astc_transcode" if source == "ours" else "astc_effort", "name": "p15_1_%s_%s%s" % (key, source, effort),
                   "material": material, "resolution": ref[0].shape[0], "mip": "levels 0 to 5, 18 encodes per level",
                   "device": "cpu (astcenc %s)" % effort, "source": source, "effort": effort, "folder": folder if source == "ours" else None,
                   "ours_direct_mse_by_level": direct_mse if source == "ours" else None,
                   "decode_seconds_pytorch_cpu": decode_seconds if source == "ours" else None, "table": table,
                   "level0_encode_seconds_same_block": {b: same(b) for b in BLOCKS}}
            rec["run_id"] = log_run(rec)
            print(rec["run_id"], rec["name"], "level 0, 6x6 everywhere: %.2f dB, %.2f s" % (
                metrics.psnr_from_mse((3 * table[0]["color"]["6x6"]["mse"][0] + 3 * table[0]["normal"]["6x6"]["mse"][0]
                                       + sum(table[0]["packed"]["6x6"]["mse"])) / 8.0), same("6x6")), flush=True)
