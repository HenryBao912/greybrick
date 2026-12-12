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

    .venv/bin/python scripts/unity_export.py materials [SOURCE]

    .venv/bin/python scripts/unity_export.py v2 [FOLDER]     default: out/p22_hutong2k_v2 (r2116)

The second recipe, v2, of the hutong wall: its file into unity/Assets/StreamingAssets/hutong_wall_v2/ and the PyTorch
decode into unity/Reference/v2/, for the check Assets/Editor/V2Check.cs.

    .venv/bin/python scripts/unity_export.py v3c [FOLDER]    default: out/p34_hutong2k_v3c (experiments/p34_v3c_shader.py)

The same for v3c (v2 with finer grids for mip levels 4 and smaller; the same file format and the same shader):
into unity/Assets/StreamingAssets/hutong_wall_v3c/ and unity/Reference/v3c/, for the check V2Check.RunV3c.

The second scene (Assets/Scenes/Materials.unity) shows up to eight materials at once. This mode writes what it loads
into unity/Assets/StreamingAssets/materials/<material>/ (about 60 MB, not in git): the codec A file of each of the
eight headline materials (out/p12_6_chain_<key>_d2, seed 0) and its ASTC baseline of the same quality, astc_same_quality/
(the cheapest -exhaustive mix of results/astc_exhaustive_mixes.json whose level-0 PSNR reaches ours, the same rule as
above). `materials_v2` in place of `materials` does the same for the second recipe (out/p22_<key>_v2), into
StreamingAssets/materials_v2/. SOURCE is the folder that holds out/ and runs_cache/ (default: the repo). An ASTC level that is not in
SOURCE/runs_cache is encoded here with astcenc -exhaustive from the reference mip chain. The list goes to
materials/materials.json.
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


def export_v2(folder, recipe="v2"):
    """A v2 file (ntc/mip_layers_container.py) of the hutong wall for the Unity project, and what its check compares with.
    recipe "v3c": a v3c file, into hutong_wall_v3c/ and unity/Reference/v3c/. Its finer grids have the bit depth of the
    other smaller grids, so the stream of bits is built in the same way.

    Into unity/Assets/StreamingAssets/hutong_wall_v2/: header.json, latents.bin, weights.bin, weights_far.bin, byte for byte.
    Into unity/Reference/v2/: export_check.json and the PyTorch decode of every level (decode_level{k}.u8, not in git).
    The original mip chain is the one of hutong_wall/original (the main export writes it)."""
    from ntc import mip_layers_container
    dest, ref = STREAMING + "_" + recipe, os.path.join(REFERENCE, recipe)
    os.makedirs(dest, exist_ok=True)
    os.makedirs(ref, exist_ok=True)
    files = ["header.json", "latents.bin", "weights.bin", "weights_far.bin"]
    for name in files:
        shutil.copyfile(os.path.join(folder, name), os.path.join(dest, name))
    sizes = {name: os.path.getsize(os.path.join(dest, name)) for name in files}
    model = mip_layers_container.load(folder)
    assert "hutong_wall" in model.cfg["material"], "the Unity scene shows the hutong wall"
    fine = [layer.get("fine_from") for layer in model.layers]
    assert (fine[0] is not None) == (recipe == "v3c") and not any(fine[1:]), "%s is not a %s file" % (folder, recipe)
    assert all((layer.get("fine_bits") or layer.get("low_bits") or layer["bits"]) == (layer.get("low_bits") or layer["bits"])
               for layer in model.layers), "the Unity shader reads the finer grids with low_bits"
    assert model.cfg.get("hidden_far") in (None, model.cfg["hidden"]), "the Unity shader has one decoder size"
    # What Unity must hold after loading, computed from the model and not from the file's bytes: the stream of bits
    # (for each layer the first grid, then the smaller grids; a cell is its latents, highest bit first), cut into
    # uints with the first bit highest, and one more uint of zeros at the end.
    bits = []
    for i, (layer, table, first) in enumerate(zip(model.layers, model.tables, model.first_rows)):
        codes = np.round((table.detach() * getattr(model, "steps%d" % i)).numpy()).astype(np.uint64).reshape(-1, layer["ch"])
        for part, width in ((codes[:first], layer["bits"]), (codes[first:], layer.get("low_bits") or layer["bits"])):
            flat = part.reshape(-1)
            bits.append(((flat[:, None] >> np.arange(width - 1, -1, -1, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8).reshape(-1))
    stream = np.packbits(np.concatenate(bits))
    padded = np.concatenate([stream, np.zeros(-len(stream) % 4 + 4, np.uint8)])
    words = padded.view(">u4").astype("<u4")
    weights = np.concatenate([p.detach().numpy().ravel() for mlp in (model.mlp, model.mlp_far) for p in mlp.parameters()]).astype("<f4")
    mips = build_mips(load_material(model.cfg["material"], model.cfg.get("size"))[0])
    psnr_levels = []
    for k, mip in enumerate(mips):
        decoded = model.decode_level(k)
        decoded.tofile(os.path.join(ref, "decode_level%d.u8" % k))
        psnr_levels.append(metrics.psnr(mip, decoded))
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    source = [r for r in runs if r.get("name") == model.cfg["name"]][-1]
    counted = sum(sizes[name] for name in files[1:])                                  # header.json is not counted
    check = {"words": int(words.size), "words_sha256": sha(words), "weights": int(weights.size), "weights_sha256": sha(weights),
             "counted_bytes": counted, "bpp": counted * 8 / model.size ** 2, "levels": len(mips),
             "decode_psnr_levels": psnr_levels, "source_run": source["run_id"],
             "source_run_psnr_levels": [m["psnr_all"] for m in source["mips"]]}
    with open(os.path.join(ref, "export_check.json"), "w") as f:
        json.dump(check, f, indent=1)
    run_id = log_unity_run({"name": "export_" + recipe, "source_folder": folder, "file_bytes": sizes, "check": check,
                            "reference_decode": "PyTorch CPU, LayeredMipCodec.decode_level(k) for every level"})
    print(run_id, "copied to", dest)
    print("  codec A %s: %d bytes = %.4f bpp; level 0 PSNR %.4f dB (%s: %.4f)" % (
        recipe, counted, check["bpp"], psnr_levels[0], source["run_id"], source["psnr_all"]))


# The eight materials of the headline table, in its order: key of the trained file, name of the material.
MATERIALS = [("hutong2k", "hutong_wall"), ("tiles101", "acg_tiles101"), ("ground054", "acg_ground054"),
             ("woodfloor051", "acg_woodfloor051"), ("fabric061", "acg_fabric061"), ("rock035", "acg_rock035"),
             ("bark012", "acg_bark012"), ("standin2k", "standin_bricks")]
MANY = "unity/Assets/StreamingAssets/materials"


def export_materials(source, v2=False):
    """The codec A file and the same-quality ASTC chain of each headline material, for the many-material scene.
    v2: the files of the second recipe (out/p22_<key>_v2, seed 0) into materials_v2/, with the ASTC mix that reaches
    the level-0 PSNR of v2 (a larger mix than the first recipe's, because v2 is better)."""
    from ntc.astc import roundtrip
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    mixes = json.load(open("results/astc_exhaustive_mixes.json"))
    listing = []
    many = MANY + "_v2" if v2 else MANY
    codec_files = FILES + ["weights_far.bin"] if v2 else FILES
    for key, material in MATERIALS:
        name = "p22_%s_v2" % key if v2 else "p12_6_chain_%s_d2" % key
        folder = os.path.join(source, "out", name)
        dest = os.path.join(many, material)
        os.makedirs(os.path.join(dest, "astc_same_quality"), exist_ok=True)
        for f in codec_files:
            shutil.copyfile(os.path.join(folder, f), os.path.join(dest, f))
        run = [r for r in runs if r.get("name") == name][-1]
        ours = run["psnr_all"]                                                   # level 0, all channels
        mix = min((m for m in mixes[material] if m["psnr"][0] >= ours), key=lambda m: m["chain_bpp"])
        header = json.load(open(os.path.join(folder, "header.json")))
        size = header["size"]
        levels = size.bit_length()
        mips, total, encoded = None, 0, 0
        for k in range(levels):
            for m, block, mode in zip(MAPS, mix["mix"], ("srgb", "normal", "linear")):
                found = None
                for cache in ("astc_exhaustive_", "astc_exh_frontier_"):
                    path = os.path.join(source, "runs_cache", cache + material, "level%d" % k, "%s_%s.astc" % (m, block))
                    if os.path.exists(path):
                        found = path
                        break
                if found is None:                                                # encode it now, as P13.5 did
                    if mips is None:
                        mips = build_mips(load_material(header["cfg"]["material"], header["cfg"].get("size"))[0])
                    level = mips[k]
                    if m == "color":
                        image = level[..., 0:3]
                    elif m == "normal":
                        image = level[..., 3:6]
                    else:                                                        # R = AO, G = roughness, as in ntc/astc.py
                        image = np.zeros(level.shape[:2] + (3,), np.uint8)
                        image[..., 0], image[..., 1] = level[..., 7], level[..., 6]
                    work = os.path.join("out", "unity_astc", material, "level%d" % k)
                    roundtrip(np.ascontiguousarray(image), block, mode, work, m, "-exhaustive")
                    found = os.path.join(work, "%s_%s.astc" % (m, block))
                    encoded += 1
                shutil.copyfile(found, os.path.join(dest, "astc_same_quality", "%s_%d.astc" % (m, k)))
                total += os.path.getsize(found) - 16                             # the file header is not stored on the GPU
        chain_bpp = total * 8 / size ** 2
        assert abs(chain_bpp - mix["chain_bpp"]) < 1e-9, (material, chain_bpp, mix["chain_bpp"])
        codec_bytes = sum(os.path.getsize(os.path.join(dest, f)) for f in codec_files[1:])   # header.json is not counted
        listing.append({"material": material, "key": key, "source_run": run["run_id"], "level0_psnr": ours,
                        "codec_bytes": codec_bytes, "codec_chain_bpp": codec_bytes * 8 / size ** 2,
                        "astc_blocks": mix["mix"], "astc_bytes": total, "astc_chain_bpp": chain_bpp,
                        "astc_level0_psnr_recorded": mix["psnr"][0], "astc_files_encoded_here": encoded})
        print("  %-18s %s  ours %.2f dB at %.3f bpp | ASTC %s %.2f dB at %.3f bpp (%d files encoded here)" % (
            material, run["run_id"], ours, codec_bytes * 8 / size ** 2, " ".join(mix["mix"]), mix["psnr"][0], chain_bpp, encoded))
    with open(os.path.join(many, "materials.json"), "w") as f:
        json.dump({"materials": listing}, f, indent=1)
    run_id = log_unity_run({"name": "export_materials_v2" if v2 else "export_materials",
                            "source": ("out/p22_<key>_v2" if v2 else "out/p12_6_chain_<key>_d2") + " (seed 0) and runs_cache/",
                            "rule": "ASTC same quality = the cheapest -exhaustive mix of results/astc_exhaustive_mixes.json "
                                    "whose level-0 PSNR reaches ours", "materials": listing})
    print(run_id, "wrote", many)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "v2":
        export_v2(sys.argv[2] if len(sys.argv) > 2 else "out/p22_hutong2k_v2")
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "v3c":
        export_v2(sys.argv[2] if len(sys.argv) > 2 else "out/p34_hutong2k_v3c", recipe="v3c")
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] in ("materials", "materials_v2"):
        export_materials(sys.argv[2] if len(sys.argv) > 2 else ".", v2=sys.argv[1] == "materials_v2")
        sys.exit(0)
    default = "out/p12_6_chain_hutong2k_d2"
    main(sys.argv[1] if len(sys.argv) > 1 else default if os.path.isdir(default) else STREAMING)
