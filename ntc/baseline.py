"""ASTC baseline runs, logged to results/runs.jsonl in the same form as our codec."""
import time

from ntc import filtered, metrics
from ntc.astc import astc_material
from ntc.data import material_tag
from ntc.run import get_material, log_run, summary_line


def run_astc(manifest, size, blocks, name):
    """blocks: {'color': '6x6', 'normal': '6x6', 'packed': '6x6'}. Returns the logged record."""
    ref = get_material(manifest, size)
    h, w, _ = ref.shape
    t0 = time.time()
    out, bits, per_texture = astc_material(ref, blocks, "runs_cache/astc_%s_%d" % (material_tag(manifest), h))
    rec = {
        "method": "astc", "name": name, "material": material_tag(manifest), "resolution": h, "mip": "0 only",
        "device": "cpu (astcenc -thorough)", "seed": None, "bits": bits, "bytes": bits / 8,
        "bpp": metrics.bpp(bits, h, w), "bits_per_texture": per_texture, "seconds": round(time.time() - t0, 1),
        **metrics.evaluate(ref, out), "filtered_4tap_psnr": filtered.four_tap(ref, out),
        "config": {"blocks": blocks, "material": manifest, "size": size},
    }
    rec["run_id"] = log_run(rec)
    print(summary_line(rec), flush=True)
    return rec


UNIFORM = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"]
# Mixed block sizes: the normal map shows errors first under lighting, so it gets the smaller block.
MIXED = [("5x5", "4x4", "6x6"), ("6x6", "5x5", "8x8"), ("8x8", "6x6", "10x10"), ("10x10", "8x8", "12x12")]


def run_astc_curve(manifest, size, uniform=UNIFORM, mixed=MIXED):
    recs = [run_astc(manifest, size, {"color": b, "normal": b, "packed": b}, "astc_" + b) for b in uniform]
    recs += [run_astc(manifest, size, {"color": c, "normal": n, "packed": p}, "astc_c%s_n%s_p%s" % (c, n, p))
             for c, n, p in mixed]
    return recs
