"""Best ASTC block-size allocation across the three textures.

The three textures are compressed independently, so bits add up and squared errors add up.
From the 6 same-block runs we can therefore score all 6x6x6 = 216 mixes without encoding them,
keep the mixes on the Pareto frontier (no other mix is both smaller and better), and then
really run those so every plotted point is a measured line in runs.jsonl.
This gives ASTC its strongest fair curve: a developer who tunes block size per texture.
"""
import itertools
import json

from ntc.baseline import UNIFORM, run_astc
from ntc.data import material_tag
from ntc.run import RUNS, get_material


def load_runs():
    with open(RUNS) as f:
        return [json.loads(line) for line in f]


def mse_of(psnr_db):
    return 10.0 ** (-psnr_db / 10.0)


def predicted_mixes(manifest, size):
    """All 216 mixes as (bpp, predicted all-channel MSE, (color, normal, packed)). size None = native."""
    tag = material_tag(manifest)
    res = get_material(manifest, size).shape[0]
    uni = {r["config"]["blocks"]["color"]: r for r in load_runs()
           if r["method"] == "astc" and r["material"] == tag and r["resolution"] == res
           and r["name"] in ["astc_" + b for b in UNIFORM]}
    mixes = []
    for c, n, p in itertools.product(UNIFORM, repeat=3):
        bits = uni[c]["bits_per_texture"]["color"] + uni[n]["bits_per_texture"]["normal"] + uni[p]["bits_per_texture"]["packed"]
        # 8 channels: color 3, normal 3, roughness 1, AO 1.
        m = (3 * mse_of(uni[c]["psnr_color"]) + 3 * mse_of(uni[n]["psnr_normal"])
             + mse_of(uni[p]["psnr_roughness"]) + mse_of(uni[p]["psnr_ao"])) / 8.0
        mixes.append((bits / float(res * res), m, (c, n, p)))
    return mixes


def pareto(mixes):
    """Keep a mix only if every cheaper mix has a larger error."""
    keep, best = [], float("inf")
    for bpp, m, blocks in sorted(mixes):
        if m < best:
            keep.append((bpp, m, blocks))
            best = m
    return keep


def run_frontier(manifest, size, max_bpp=13.0):
    res = get_material(manifest, size).shape[0]
    done = {r["name"] for r in load_runs() if r["method"] == "astc" and r["resolution"] == res
            and r["material"] == material_tag(manifest)}
    for bpp, _, (c, n, p) in pareto(predicted_mixes(manifest, size)):
        name = "astc_" + c if c == n == p else "astc_c%s_n%s_p%s" % (c, n, p)
        if bpp <= max_bpp and name not in done:
            run_astc(manifest, size, {"color": c, "normal": n, "packed": p}, name)
