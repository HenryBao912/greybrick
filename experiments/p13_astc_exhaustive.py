"""P13.1: is the ASTC baseline weak? Re-encode the headline ASTC rows with astcenc -exhaustive and compare with -thorough.

Usage: p13_astc_exhaustive.py MATERIAL...     keys of scripts/mip_report.py: hutong2k, tiles101, ..., standin2k
For each material, the two ASTC chains the headline table uses (equal chain memory, and equal level-0 quality), with the
same block sizes, every level encoded with -exhaustive in its own cache folder. Logged with method "astc_exhaustive",
so no existing table picks these rows up.
"""
import json
import sys
import time

sys.path.insert(0, ".")
from ntc import metrics  # noqa: E402
from ntc.astc import astc_material  # noqa: E402
from ntc.data import material_tag  # noqa: E402
from ntc.mip_run import level_rows  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import get_material, log_run  # noqa: E402

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
runs = {r["run_id"]: r for r in map(json.loads, open("results/runs.jsonl"))}
report = {row["material"]: row for row in json.load(open("results/mip_report.json"))}
for key in sys.argv[1:]:
    row = report[KEYS[key]]
    for role, run_id in (("equal_memory", row["astc_same_bits"]), ("equal_quality", row["astc_equal_quality"])):
        thorough = runs[run_id]
        cfg = thorough["config"]
        mips = build_mips(get_material(cfg["material"], cfg["size"]))
        t0 = time.time()
        decoded, bits = [], 0
        for k, m in enumerate(mips):
            out, level_bits, _ = astc_material(m, cfg["blocks"], "runs_cache/astc_exhaustive_%s/level%d" % (material_tag(cfg["material"]), k),
                                               quality="-exhaustive")
            decoded.append(out)
            bits += level_bits
        rows = level_rows(mips, decoded)
        rec = {"method": "astc_exhaustive", "name": "p13_1_exhaustive_%s_%s" % (key, role), "material": material_tag(cfg["material"]),
               "resolution": mips[0].shape[0], "mip": "full chain; top-level metrics are level 0", "device": "cpu (astcenc -exhaustive)",
               "seed": None, "bits": bits, "bytes": bits / 8, "bpp": metrics.bpp(bits, *mips[0].shape[:2]),
               "seconds": round(time.time() - t0, 1), "thorough_run": run_id, "thorough_seconds": thorough["seconds"],
               "gain_over_thorough_by_level_db": [e["psnr_all"] - t["psnr_all"] for e, t in zip(rows, thorough["mips"])],
               **{k: v for k, v in rows[0].items() if k not in ("level", "size")}, "mips": rows, "config": {**cfg, "quality": "-exhaustive"}}
        rec["run_id"] = log_run(rec)
        print("%s %-40s %s  level 0: %.2f dB (thorough %s: %.2f, %+.2f)  gain by level: %s  %.0fs (thorough %.0fs)" % (
            rec["run_id"], rec["name"], cfg["blocks"], rec["psnr_all"], run_id, thorough["psnr_all"],
            rec["psnr_all"] - thorough["psnr_all"], " ".join("%+.2f" % g for g in rec["gain_over_thorough_by_level_db"]),
            rec["seconds"], thorough["seconds"]), flush=True)
