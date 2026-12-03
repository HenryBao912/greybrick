"""The break-even of the compressed texel cache against ASTC, from the records in results/unity_runs.jsonl.

    python unity/Checks/astc_cache_breakeven.py

Sizes are computed from the formats, as in the many-materials section of docs/unity-demo.md:
  codec A, one material   2,410,084 bytes of latents and weights
  cache texture           RGBA8: two textures, 38 slots of 66x66 per row; ASTC 4x4: one texture, 12 slots of 204x68
                          per row, and what a frame's tiles pass through: the block texture (51 x 544 texels of
                          16 bytes) and two RGBA8 textures of 68 x 2,176 texels
  slots                   the capacity and 7 always-present tiles per material
  page table              8,832 bytes per material;  feedback picture 194,400 bytes at 1920x1080
  ASTC                    the full chain of the cheapest -exhaustive mix that reaches a level-0 quality: that of
                          codec A's decode (`before`) or that of the compressed cache (`after`), from the last
                          astc_cache_quality record
With N materials the first N of the eight are loaded, in the order of the headline table.
Beyond 8 materials everything is arithmetic with the means of the eight; nothing was run there.
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MATERIAL = 2410084
CAPACITIES = [628, 1256, 2512]


def cache_bytes(capacity, materials, astc):
    slots = capacity + 7 * materials
    if astc:
        return 12 * 204 * math.ceil(slots / 12) * 68 + 51 * 544 * 16 + 2 * 68 * 2176 * 4
    return 2 * 4 * 38 * 66 * math.ceil(slots / 38) * 66


def mode_bytes(capacity, materials, astc):
    return materials * MATERIAL + cache_bytes(capacity, materials, astc) + materials * 8832 + 194400


def main():
    records = [json.loads(line) for line in open(os.path.join(ROOT, "results", "unity_runs.jsonl"))]
    quality = [r for r in records if r["name"] == "astc_cache_quality"][-1]
    rows = quality["rows"]
    print("from", quality["run_id"], "\n")
    mb = lambda b: "%6.2f" % (b / 1e6)
    for label, key, astc in (("RGBA8 cache, ASTC at the quality of codec A's decode", "baseline_for_before", False),
                             ("ASTC 4x4 cache, ASTC at the quality of what the cache holds", "baseline_for_after", True),
                             ("ASTC 4x4 cache against ASTC at the quality of codec A's decode (not an equal comparison)", "baseline_for_before", True)):
        print(label)
        print("  materials |   ASTC | cache " + " | ".join("%5d tiles" % c for c in CAPACITIES))
        for n in (1, 2, 4, 8):
            base = sum(r[key]["gpu_bytes"] for r in rows[:n])
            print("  %9d | %s |       " % (n, mb(base)) + " | ".join("  %s MB" % mb(mode_bytes(c, n, astc)) for c in CAPACITIES))
        per = sum(r[key]["gpu_bytes"] for r in rows) / 8.0
        saving = per - MATERIAL - 8832
        print("  arithmetic beyond 8: ASTC %.2f MB a material, codec A %.2f MB, so each one more saves %.2f MB" % (per / 1e6, MATERIAL / 1e6, saving / 1e6))
        for c in CAPACITIES:
            # the smallest N at which the cache mode is smaller; the cache grows by 7 tiles a material
            n = 1
            while n < 2000 and mode_bytes(c, n, astc) >= n * per:
                n += 1
            at64 = 64 * per / mode_bytes(c, 64, astc)
            print("    %5d tiles: cache %s MB with 8 materials; smaller than ASTC from %d materials; at 64 materials ASTC %.0f MB, cache mode %.0f MB, %.2fx"
                  % (c, mb(cache_bytes(c, 8, astc)).strip(), n, 64 * per / 1e6, mode_bytes(c, 64, astc) / 1e6, at64))
        print()


if __name__ == "__main__":
    main()
