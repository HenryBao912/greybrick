"""Hand everything the Unity demo needs to the Unity project, and write the PyTorch reference for its checks.

    .venv/bin/python scripts/unity_export.py [FOLDER]     default: out/p12_6_chain_hutong2k_d2 (r1049, the headline file)

In a fresh clone that folder and runs_cache/ do not exist. The codec A file and the ASTC baseline are already in
unity/Assets/StreamingAssets/hutong_wall/, so the script then reads them from there and only writes what is not in git:
the reference mip chain and the PyTorch decode.

Unity reads the codec A container itself, so the "export" is a copy of files, byte for byte.
Into unity/Assets/StreamingAssets/hutong_wall/ (what the scene loads):
  header.json, latents.bin, weights.bin     the codec A file
  astc_same_size/, astc_same_quality/       the ASTC baseline (astcenc -exhaustive), one .astc file per map and mip level
  original/level{k}.u8                      the uncompressed reference mip chain (ntc.mips.build_mips), size x size x 8
                                            bytes per level: what ASTC and codec A were given to compress (not in git)
Into unity/Reference/ (what the checks compare against; the .u8 files are not in git):
  export_check.json      hashes of the latent cells and weights as Unity must hold them, and the recorded scores
  decode_level{k}.u8     the PyTorch decode of every level (the decode evaluate.py scores)
The run is logged in results/unity_runs.jsonl.
"""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import metrics, mip_container  # noqa: E402
from ntc.data import load_material  # noqa: E402
from ntc.mips import build_mips  # noqa: E402

STREAMING = "unity/Assets/StreamingAssets/hutong_wall"
REFERENCE = "unity/Reference"
LOG = "results/unity_runs.jsonl"
FILES = ["header.json", "latents.bin", "weights.bin"]
# The ASTC baseline, from the -exhaustive files of P13 (block sizes for color, normal, packed).
# same size: the mix nearest our 4.57 bpp. same quality: the cheapest mix that reaches our level-0 PSNR.
ASTC_DIR = "runs_cache/astc_exhaustive_hutong_wall"
ASTC_SETS = {"astc_same_size": ["10x10", "10x10", "12x12"], "astc_same_quality": ["8x8", "5x5", "12x12"]}
MAPS = ["color", "normal", "packed"]


def log_unity_run(record):
    """Same form as Assets/Scripts/RunLog.cs: the id is the line number."""
    count = sum(1 for _ in open(LOG)) if os.path.exists(LOG) else 0
    record = {"run_id": "u%04d" % (count + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "unity", **record}
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record["run_id"]


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def copy_astc(levels):
    """Copy the baseline files and return, per set, its blocks, bytes (without file headers) and recorded scores."""
    recorded = json.load(open("results/astc_exhaustive_mixes.json"))["hutong_wall"]
    out = {}
    for name, blocks in ASTC_SETS.items():
        os.makedirs(os.path.join(STREAMING, name), exist_ok=True)
        total = 0
        for k in range(levels):
            for m, block in zip(MAPS, blocks):
                src = os.path.join(ASTC_DIR, "level%d" % k, "%s_%s.astc" % (m, block))
                dst = os.path.join(STREAMING, name, "%s_%d.astc" % (m, k))
                if os.path.exists(src):
                    shutil.copyfile(src, dst)
                else:                                                    # fresh clone: the copy in the Unity project
                    src = dst
                total += os.path.getsize(src) - 16                       # the 16-byte file header is not stored on the GPU
        row = [r for r in recorded if r["mix"] == blocks][0]              # the Python score of this mix (astcenc decode)
        out[name] = {"blocks": blocks, "bytes": total, "recorded_chain_bpp": row["chain_bpp"], "recorded_psnr_levels": row["psnr"]}
    return out


def main(folder):
    os.makedirs(STREAMING, exist_ok=True)
    os.makedirs(REFERENCE, exist_ok=True)
    if os.path.abspath(folder) != os.path.abspath(STREAMING):
        for name in FILES:
            shutil.copyfile(os.path.join(folder, name), os.path.join(STREAMING, name))
    sizes = {name: os.path.getsize(os.path.join(STREAMING, name)) for name in FILES}

    # What Unity must hold after loading. Computed from the model, not from the raw bytes,
    # so the C# loader's reading of the bit layout is checked against the trainer's.
    model = mip_container.load(folder)
    codes = np.round((model.table.detach() * model.row_steps).numpy()).astype(np.uint32)   # (cells, 8) integer codes
    first = int(model.gsize[0]) ** 2                                                  # cells of grid 0
    # One uint per cell, latent 0 in the highest bits: the order the file stores them in.
    cells0 = sum(codes[:first, c] << (model.bits * (7 - c)) for c in range(8))
    cells1 = sum(codes[first:, c] << (model.low_bits * (7 - c)) for c in range(8))
    cells = np.concatenate([cells0, cells1]).astype("<u4")
    weights = np.concatenate([p.detach().numpy().ravel() for p in model.mlp.parameters()]).astype("<f4")

    # The reference mip chain (the "Original" mode) and the PyTorch decode of every level, with its score per level.
    material_path = model.cfg["material"]
    os.makedirs(os.path.join(STREAMING, "original"), exist_ok=True)
    mips = build_mips(load_material(material_path, model.cfg.get("size"))[0])
    psnr_levels = []
    for k, mip in enumerate(mips):
        decoded = model.decode_level(k)
        mip.tofile(os.path.join(STREAMING, "original", "level%d.u8" % k))
        decoded.tofile(os.path.join(REFERENCE, "decode_level%d.u8" % k))
        psnr_levels.append(metrics.psnr(mip, decoded))

    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    source = [r for r in runs if r.get("name") == model.cfg["name"]][0]
    counted = sizes["latents.bin"] + sizes["weights.bin"]                             # header.json is not counted
    check = {"cells": int(cells.size), "cells_sha256": sha(cells), "weights": int(weights.size), "weights_sha256": sha(weights),
             "counted_bytes": counted, "bpp": counted * 8 / model.size ** 2, "levels": len(mips),
             "decode_psnr_levels": psnr_levels, "source_run": source["run_id"],
             "source_run_psnr_levels": [m["psnr_all"] for m in source["mips"]], "astc": copy_astc(len(mips))}
    with open(os.path.join(REFERENCE, "export_check.json"), "w") as f:
        json.dump(check, f, indent=1)
    run_id = log_unity_run({"name": "export", "source_folder": folder, "file_bytes": sizes, "check": check,
                            "reference_decode": "PyTorch CPU, MipCodec.decode_level(k) for every level",
                            "astc_source": ASTC_DIR + " (astcenc -exhaustive, P13); scores from results/astc_exhaustive_mixes.json"})
    print(run_id, "copied to", STREAMING)
    print("  codec A: %d bytes = %.4f bpp; level 0 PSNR %.4f dB (%s: %.4f)" % (
        counted, check["bpp"], psnr_levels[0], source["run_id"], source["psnr_all"]))
    for name, a in check["astc"].items():
        print("  %s %s: %d bytes = %.4f bpp (recorded %.4f); recorded level 0 PSNR %.3f dB" % (
            name, a["blocks"], a["bytes"], a["bytes"] * 8 / model.size ** 2, a["recorded_chain_bpp"], a["recorded_psnr_levels"][0]))


if __name__ == "__main__":
    default = "out/p12_6_chain_hutong2k_d2"
    main(sys.argv[1] if len(sys.argv) > 1 else default if os.path.isdir(default) else STREAMING)
