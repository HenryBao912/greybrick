"""What the compressed texel cache holds on level 0, scored the way the repo scores everything else.

    python unity/Checks/astc_cache_quality.py      reads unity/Build/astc_check/<material>.level0.blocks,
                                                  written by AstcEncodeCheck.Level0 (the GPU encoder, all 1,024 tiles)

For each of the eight materials:
  before   codec A's decode of level 0 (PyTorch, from the file in unity/Assets/StreamingAssets/materials/)
  after    the same level as the compressed cache holds it: the GPU's ASTC 4x4 blocks, decoded by astcenc, the
           borders of the tiles cut away, normal Z rebuilt from X and Y
  All-channel PSNR over the 8 channels against the original level 0, as the headline table scores level 0.
  Then the ASTC baseline for a comparison at equal quality: the cheapest -exhaustive mix of
  results/astc_exhaustive_mixes.json whose level-0 PSNR reaches `after` (the rule of the many-materials section,
  there applied to `before`).
  For comparison only, not a run of the cache: `before` compressed by astcenc 4x4 at -fast and -thorough in place
  of the GPU encoder. That is what a better encoder in the cache could reach.
Appends one line to results/unity_runs.jsonl.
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
sys.path.insert(0, ROOT)
import astc_blocks as ab  # noqa: E402
from ntc import metrics, mip_container  # noqa: E402
from ntc.data import load_material  # noqa: E402

ASTCENC = os.path.join(ROOT, "tools", "astcenc", "bin", "astcenc")
FOLDER = os.path.join(ROOT, "unity", "Build", "astc_check")
LOG = os.path.join(ROOT, "results", "unity_runs.jsonl")
NAMES = ["hutong_wall", "acg_tiles101", "acg_ground054", "acg_woodfloor051", "acg_fabric061", "acg_rock035", "acg_bark012", "standin_bricks"]
TEXELS = 2048 * 2048


def rebuild_z(x, y):
    fx, fy = x.astype(np.float64) / 255.0 * 2.0 - 1.0, y.astype(np.float64) / 255.0 * 2.0 - 1.0
    z = np.sqrt(np.clip(1.0 - fx * fx - fy * fy, 0.0, 1.0))
    return np.floor((z * 0.5 + 0.5) * 255.0 + 0.5).astype(np.uint8)


def eight(colour, nx, ny, roughness, ao):
    return np.concatenate([colour, nx[..., None], ny[..., None], rebuild_z(nx, ny)[..., None], roughness[..., None], ao[..., None]], axis=-1)


def gpu_level0(name, work):
    """The 2048x2048 level as the cache's ASTC tiles hold it: three big ASTC pictures of 32x32 tiles of 68x68."""
    raw = np.fromfile(os.path.join(FOLDER, name + ".level0.blocks"), dtype=np.uint8).reshape(32, 32, 17, 51, 16)
    maps = []
    for m in range(3):
        big = raw[:, :, :, 17 * m:17 * m + 17].transpose(0, 2, 1, 3, 4).reshape(544 * 544, 16)
        ab.write_astc(os.path.join(work, "big.astc"), big, 2176, 2176)
        subprocess.run([ASTCENC, "-dl", os.path.join(work, "big.astc"), os.path.join(work, "big.png")], check=True, capture_output=True)
        dec = np.asarray(Image.open(os.path.join(work, "big.png")).convert("RGBA")).reshape(32, 68, 32, 68, 4)
        maps.append(dec[:, 2:66, :, 2:66].reshape(2048, 2048, 4))
    return eight(maps[0][..., :3], maps[1][..., 0], maps[1][..., 3], maps[2][..., 3], maps[2][..., 0])


def astcenc_level0(before, quality, work):
    def trip(rgb, normal=False):
        Image.fromarray(np.ascontiguousarray(rgb)).save(os.path.join(work, "s.png"))
        subprocess.run([ASTCENC, "-cl", os.path.join(work, "s.png"), os.path.join(work, "s.astc"), "4x4", quality] + (["-normal"] if normal else []),
                       check=True, capture_output=True)
        subprocess.run([ASTCENC, "-dl", os.path.join(work, "s.astc"), os.path.join(work, "sd.png")], check=True, capture_output=True)
        return np.asarray(Image.open(os.path.join(work, "sd.png")).convert("RGBA"))
    c = trip(before[..., :3])
    n = trip(before[..., 3:6], normal=True)
    packed = np.zeros((2048, 2048, 3), np.uint8)
    packed[..., 0], packed[..., 1] = before[..., 7], before[..., 6]
    p = trip(packed)
    return eight(c[..., :3], n[..., 0], n[..., 3], p[..., 1], p[..., 0])


def cheapest(mixes, target):
    ok = [m for m in mixes if m["psnr"][0] >= target]
    return min(ok, key=lambda m: m["chain_bpp"]) if ok else None


def main():
    os.chdir(ROOT)
    work = tempfile.mkdtemp()
    all_mixes = json.load(open("results/astc_exhaustive_mixes.json"))
    rows = []
    print("%-17s %7s %7s %7s | %8s %8s | %-22s %6s | %-22s %6s" % (
        "material", "before", "after", "cost", "-fast", "-thorou", "ASTC mix for before", "MB", "ASTC mix for after", "MB"))
    for name in NAMES:
        model = mip_container.load(os.path.join("unity", "Assets", "StreamingAssets", "materials", name))
        original = load_material(model.cfg["material"], model.cfg.get("size"))[0]
        before = model.decode_level(0)
        after = gpu_level0(name, work)
        row = {"material": name, "before": metrics.psnr(original, before), "after": metrics.psnr(original, after),
               "after_against_before": metrics.psnr(before, after),
               "if_astcenc_fast": metrics.psnr(original, astcenc_level0(before, "-fast", work)),
               "if_astcenc_thorough": metrics.psnr(original, astcenc_level0(before, "-thorough", work))}
        for key, target in (("baseline_for_before", row["before"]), ("baseline_for_after", row["after"]),
                            ("baseline_if_astcenc_fast", row["if_astcenc_fast"])):
            mix = cheapest(all_mixes[name], target)
            row[key] = {"mix": mix["mix"], "chain_bpp": mix["chain_bpp"], "level0_psnr": mix["psnr"][0],
                        "gpu_bytes": int(round(mix["chain_bpp"] * TEXELS / 8.0))}
        rows.append(row)
        b, a = row["baseline_for_before"], row["baseline_for_after"]
        print("%-17s %7.2f %7.2f %7.2f | %8.2f %8.2f | %-22s %6.2f | %-22s %6.2f" % (
            name, row["before"], row["after"], row["before"] - row["after"], row["if_astcenc_fast"], row["if_astcenc_thorough"],
            " ".join(b["mix"]), b["gpu_bytes"] / 1e6, " ".join(a["mix"]), a["gpu_bytes"] / 1e6))
    cost = sorted(r["before"] - r["after"] for r in rows)
    total = lambda key: sum(r[key]["gpu_bytes"] for r in rows) / 1e6
    print("\nthe second compression costs %.2f to %.2f dB on level 0, median %.2f" % (cost[0], cost[-1], (cost[3] + cost[4]) / 2))
    print("ASTC at the quality of `before`: %.2f MB for the eight; at the quality of `after`: %.2f MB; if the cache used astcenc -fast: %.2f MB"
          % (total("baseline_for_before"), total("baseline_for_after"), total("baseline_if_astcenc_fast")))
    lines = sum(1 for _ in open(LOG))
    record = {"run_id": "u%04d" % (lines + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "unity", "name": "astc_cache_quality",
              "what": "level 0 of the eight materials as the compressed texel cache holds it (all 1,024 tiles through the GPU encoder, "
                      "decoded by astcenc, borders cut, normal Z rebuilt), all-channel PSNR over 8 channels against the original level 0; "
                      "before = codec A's decode (PyTorch); after_against_before = the second compression alone; if_astcenc_* = the decode "
                      "compressed by astcenc 4x4 in place of the GPU encoder (not a run of the cache); baseline_* = the cheapest "
                      "-exhaustive ASTC mix of results/astc_exhaustive_mixes.json whose level-0 PSNR reaches that quality, gpu_bytes "
                      "= its full chain; scored by unity/Checks/astc_cache_quality.py",
              "rows": rows}
    if "--no-log" not in sys.argv:
        with open(LOG, "a") as f:
            f.write(json.dumps(record) + "\n")
        print("logged as", record["run_id"])


if __name__ == "__main__":
    main()
