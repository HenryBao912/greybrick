"""Scores the ASTC blocks that the compute shader made for real tiles (stage 1 of the compressed texel cache).

    python unity/Checks/astc_tile_check.py            reads unity/Build/astc_check/, written by AstcEncodeCheck.Run

For every tile (see unity/Assets/Editor/AstcEncodeCheck.cs for the files):
  1. The blocks are valid ASTC: astcenc decodes them, and the hardware's decode of the same blocks (the .gpu
     file) agrees with astcenc's within 1 of 255 (the two round the 16-bit result in different ways).
  2. The GPU encoder is the reference encoder: for the blocks that lie fully inside the uncompressed tile, the
     share whose 16 bytes equal those of unity/Checks/astc_blocks.py on the same texels.
  3. Quality: PSNR of the decoded blocks against the tile before the second compression, on its 64x64 texels,
     per map; and the same for astcenc -fast and -thorough at 4x4 on those texels.
Prints a table per material and appends one line to results/unity_runs.jsonl.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import astc_blocks as ab  # noqa: E402

ASTCENC = os.path.join(ROOT, "tools", "astcenc", "bin", "astcenc")
FOLDER = os.path.join(ROOT, "unity", "Build", "astc_check")
LOG = os.path.join(ROOT, "results", "unity_runs.jsonl")
MAPS = ["colour", "normal_xy", "ao_roughness"]


def astcenc_decode(block_bytes, size, work):
    """(blocks, 16) uint8 -> (size, size, 4) uint8, by astcenc."""
    ab.write_astc(os.path.join(work, "t.astc"), block_bytes, size, size)
    subprocess.run([ASTCENC, "-dl", os.path.join(work, "t.astc"), os.path.join(work, "t.png")], check=True, capture_output=True)
    return np.asarray(Image.open(os.path.join(work, "t.png")).convert("RGBA"))


def astcenc_roundtrip(rgb, quality, work, normal=False):
    Image.fromarray(rgb).save(os.path.join(work, "s.png"))
    args = [ASTCENC, "-cl", os.path.join(work, "s.png"), os.path.join(work, "s.astc"), "4x4", quality]
    subprocess.run(args + (["-normal"] if normal else []), check=True, capture_output=True)
    subprocess.run([ASTCENC, "-dl", os.path.join(work, "s.astc"), os.path.join(work, "sd.png")], check=True, capture_output=True)
    return np.asarray(Image.open(os.path.join(work, "sd.png")).convert("RGBA"))


def psnr(sq, count):
    return 999.0 if sq == 0 else 10.0 * np.log10(255.0 ** 2 * count / sq)


def main():
    meta = json.load(open(os.path.join(FOLDER, "tiles.json")))
    work = tempfile.mkdtemp()
    methods = ["gpu_encoder", "reference_encoder", "astcenc_fast", "astcenc_thorough"]
    sq = {}                       # (material, method, map) -> sum of squares
    n = {}                        # (material, map) -> values
    worst_gpu, flipped, same_blocks, inside_blocks = 0, 0, 0, 0
    differ_gpu, values_gpu = 0, 0
    for name in meta["tiles"]:
        material = name[:name.rindex("_L")]
        raw = np.fromfile(os.path.join(FOLDER, name + ".blocks"), dtype=np.uint8).reshape(17, 51, 16)
        gpu = np.fromfile(os.path.join(FOLDER, name + ".gpu"), dtype=np.uint8).reshape(68, 204, 4)
        a = np.fromfile(os.path.join(FOLDER, name + ".a"), dtype=np.uint8).reshape(66, 66, 4)
        b = np.fromfile(os.path.join(FOLDER, name + ".b"), dtype=np.uint8).reshape(66, 66, 4)
        dec = [astcenc_decode(raw[:, 17 * m:17 * m + 17].reshape(-1, 16), 68, work) for m in range(3)]

        # 1. hardware against astcenc
        side = np.concatenate(dec, axis=1).astype(int)
        d = np.abs(gpu.astype(int) - side)
        if d.max() > 1 and np.abs(gpu[::-1].astype(int) - side).max() <= 1:
            flipped += 1
            d = np.abs(gpu[::-1].astype(int) - side)
        worst_gpu = max(worst_gpu, int(d.max()))
        differ_gpu += int((d > 0).sum())
        values_gpu += d.size

        # The tile before the second compression: 64x64 texels, without the borders.
        before = {"colour": a[1:65, 1:65, :3], "normal_xy": np.stack([a[1:65, 1:65, 3], b[1:65, 1:65, 0]], -1),
                  "ao_roughness": np.stack([b[1:65, 1:65, 3], b[1:65, 1:65, 2]], -1)}
        got = {"colour": dec[0][2:66, 2:66, :3], "normal_xy": dec[1][2:66, 2:66][..., [0, 3]], "ao_roughness": dec[2][2:66, 2:66][..., [0, 3]]}

        # 2. the reference encoder on the texels the uncompressed tile holds: tile texels -1..64 = blocks 1..15 whole.
        # In the uncompressed slot those are rows and columns 3..62 (texel 2 of the tile is index 3).
        inner = slice(3, 63)
        e0, e1, wt = ab.encode_rgb(ab.to_blocks(a[inner, inner, :3]))
        ref_c = ab.pack_rgb(e0, e1, wt).reshape(15, 15, 16)
        same_blocks += int((ref_c == raw[1:16, 1:16]).all(-1).sum())
        for m, two in ((1, np.stack([a[inner, inner, 3], b[inner, inner, 0]], -1)), (2, np.stack([b[inner, inner, 3], b[inner, inner, 2]], -1))):
            l0, l1, wl, wa = ab.encode_la(ab.to_blocks(two))
            ref = ab.pack_la(l0, l1, wl, wa).reshape(15, 15, 16)
            same_blocks += int((ref == raw[1:16, 17 * m + 1:17 * m + 16]).all(-1).sum())
        inside_blocks += 3 * 225

        # 3. quality on the 64x64 texels
        results = {"gpu_encoder": got}
        e0, e1, wt = ab.encode_rgb(ab.to_blocks(before["colour"]))
        ref = {"colour": ab.from_blocks(ab.decode_rgb(e0, e1, wt), 64, 64)}
        for key in ("normal_xy", "ao_roughness"):
            l0, l1, wl, wa = ab.encode_la(ab.to_blocks(before[key]))
            ref[key] = ab.from_blocks(ab.decode_la(l0, l1, wl, wa), 64, 64)
        results["reference_encoder"] = ref
        normal_rgb = np.stack([a[1:65, 1:65, 3], b[1:65, 1:65, 0], b[1:65, 1:65, 1]], -1)
        packed_rgb = np.stack([b[1:65, 1:65, 3], b[1:65, 1:65, 2], np.zeros((64, 64), np.uint8)], -1)
        for label, q in (("astcenc_fast", "-fast"), ("astcenc_thorough", "-thorough")):
            results[label] = {
                "colour": astcenc_roundtrip(np.ascontiguousarray(before["colour"]), q, work)[..., :3],
                "normal_xy": astcenc_roundtrip(normal_rgb, q, work, normal=True)[..., [0, 3]],
                "ao_roughness": astcenc_roundtrip(packed_rgb, q, work)[..., [0, 1]],
            }
        for key in MAPS:
            n[(material, key)] = n.get((material, key), 0) + before[key].size
            for method in methods:
                e = ((results[method][key].astype(float) - before[key].astype(float)) ** 2).sum()
                sq[(material, method, key)] = sq.get((material, method, key), 0.0) + e

    materials = sorted({k[0] for k in n}, key=[t[:t.rindex("_L")] for t in meta["tiles"]].index)
    rows = []
    print("PSNR in dB against the tile before the second compression; 12 tiles per material\n")
    print("%-18s %-13s %s" % ("material", "map", "  ".join("%17s" % m for m in methods)))
    total_sq, total_n = {}, {}
    for material in materials + ["all eight"]:
        for key in MAPS:
            if material != "all eight":
                vals = [psnr(sq[(material, method, key)], n[(material, key)]) for method in methods]
                for method in methods:
                    total_sq[(method, key)] = total_sq.get((method, key), 0.0) + sq[(material, method, key)]
                total_n[key] = total_n.get(key, 0) + n[(material, key)]
            else:
                vals = [psnr(total_sq[(method, key)], total_n[key]) for method in methods]
            print("%-18s %-13s %s" % (material, key, "  ".join("%17.2f" % v for v in vals)))
            rows.append('{"material": "%s", "map": "%s", %s}' % (material, key, ", ".join('"%s": %.2f' % (m, v) for m, v in zip(methods, vals))))
    print("\nhardware decode against astcenc's decode of the same blocks: largest difference %d of 255, %.2f%% of %d values differ, %d of %d tiles read upside down"
          % (worst_gpu, 100.0 * differ_gpu / values_gpu, values_gpu, flipped, len(meta["tiles"])))
    print("blocks equal to the reference encoder's, byte for byte: %d of %d (%.2f%%)" % (same_blocks, inside_blocks, 100.0 * same_blocks / inside_blocks))
    print("cost of 32 tiles in one frame, wall-clock in the editor: RGBA8 cache %.2f ms, ASTC cache %.2f ms"
          % (meta["ms_for_32_tiles_rgba8_mean"], meta["ms_for_32_tiles_astc_mean"]))

    lines = sum(1 for _ in open(LOG))
    run_id = "u%04d" % (lines + 1)
    record = ('{"run_id": "%s", "time": "%s", "method": "unity", "name": "astc_encode_check", '
              '"what": "the ASTC 4x4 blocks that TexelCache.compute makes for 12 tiles of each of 8 materials (6 of level 0, 3 of level 1, '
              '2 of level 2, 1 of level 3); PSNR in dB against the tile before the second compression, on its 64x64 texels, per map; '
              'astcenc 4x4 on the same texels for comparison; scored by unity/Checks/astc_tile_check.py", '
              '"device": "%s", "unity": "%s", "tiles": %d, '
              '"hardware_decode_against_astcenc_decode": {"largest_difference": %d, "values": %d, "differ": %d}, '
              '"blocks_inside_the_uncompressed_tile": %d, "blocks_equal_to_the_reference_encoder": %d, '
              '"ms_for_32_tiles_rgba8_mean": %s, "ms_for_32_tiles_astc_mean": %s, "timing_rounds": %d, "rows": [%s]}\n'
              % (run_id, time.strftime("%Y-%m-%d %H:%M:%S"), meta["device"], meta["unity"], len(meta["tiles"]), worst_gpu, values_gpu, differ_gpu,
                 inside_blocks, same_blocks, meta["ms_for_32_tiles_rgba8_mean"], meta["ms_for_32_tiles_astc_mean"], meta["timing_rounds"], ", ".join(rows)))
    if "--no-log" not in sys.argv:
        with open(LOG, "a") as f:
            f.write(record)
        print("logged as", run_id)


if __name__ == "__main__":
    main()
