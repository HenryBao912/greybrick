"""P33: a first screening of other memory sizes. Development materials only, no pass or fail, nothing is frozen.

Why: every recipe so far has one size, about 4.6 bits per pixel. RTXNTC and ASTC offer a range. This asks what the v3c
design gives at about 3 and at about 7 to 8 bits per pixel, with three grid layouts for each. The decoders (64,48,32
for every level), the finer grids for the small levels, the fast loop and TF32 are those of v3c (experiments/p31_v3c.py).

  lo_a  2.94 bpp   4 channels of 2 bits at half resolution, 4 channels of 2 bits at quarter resolution (blend)
  lo_b  2.93 bpp   3 channels of 2 bits at half resolution, 4 channels of 4 bits at quarter resolution (blend)
  lo_c  3.13 bpp   both grids one step coarser with more bits: 8 channels of 4 bits at quarter resolution,
                   4 channels of 8 bits at an eighth (blend)
  hi_a  6.97 bpp   8 channels of 2 bits at half resolution, 8 channels of 4 bits at quarter resolution (blend)
  hi_b  7.67 bpp   6 channels of 4 bits at half resolution, 4 channels of 4 bits at quarter resolution (blend)
  hi_c  8.15 bpp   three grids: 8 channels of 2 bits and 4 channels of 2 bits (blend) at half resolution,
                   4 channels of 4 bits at quarter resolution (blend)
The shaders of this repo read two grids with at most 16 bits per cell in the first one; hi_b and hi_c go beyond that.
This is a screening in Python, not a recipe.

Runs: each variant on the eight development materials with seed 0, and with seeds 1 and 2 on Tiles101 and Rock035:
72 runs, about 4 hours on an RTX 4080. Names p33_<key>_<variant>[_seedN].
The comparison (codec A minus RTXNTC at the same chain memory, levels 0 to 5, from the RTXNTC records of the same
materials at six rates) is made from the records afterwards. Tiles101 and Rock035 run first, so a stop after 36 runs
still leaves three seeds of every variant on two materials.

Usage, from the repo root (records in the file that NTC_RUNS names):
  p33_rates.py          every run that has no record yet
  p33_rates.py plan     which runs have their record
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p17_bench30 import environment, keep_awake, step  # noqa: E402
from p20_reserves import v2_config  # noqa: E402
from p29_v3 import DEV, FAST, THREE_SEEDS, records, seed_part  # noqa: E402
from p31_v3c import V3C  # noqa: E402

from ntc.mip_run import run_mip  # noqa: E402


def layer(shift, ch, bits, low, blend, fine=None):
    d = {"shift": shift, "ch": ch, "bits": bits, "low_bits": low, "blend": blend}
    if fine is not None:
        d["fine_from"] = fine
    return d


VARIANTS = {
    "lo_a": [layer(1, 4, 2, 4, False, 2), layer(2, 4, 2, 4, True)],
    "lo_b": [layer(1, 3, 2, 4, False, 2), layer(2, 4, 4, 8, True)],
    "lo_c": [layer(2, 8, 4, 4, False, 1), layer(3, 4, 8, 8, True)],
    "hi_a": [layer(1, 8, 2, 4, False, 2), layer(2, 8, 4, 8, True)],
    "hi_b": [layer(1, 6, 4, 4, False, 2), layer(2, 4, 4, 8, True)],
    "hi_c": [layer(1, 8, 2, 4, False, 2), layer(1, 4, 2, 4, True, 2), layer(2, 4, 4, 8, True)],
}


def runs():
    rows = []
    for keys, seeds in ((THREE_SEEDS, (0, 1, 2)), ([k for k in DEV if k not in THREE_SEEDS], (0,))):
        for seed in seeds:
            for key in keys:
                for name, layers in VARIANTS.items():
                    rows.append(("p33_%s_%s%s" % (key, name, seed_part(seed)), "textures/%s/material.json" % DEV[key][0], seed,
                                 {**V3C, "layers": layers}))
    return rows


def main():
    rows = runs()
    if sys.argv[1:] == ["plan"]:
        recs = records()
        print("%d of %d runs have their record" % (sum(r[0] in recs for r in rows), len(rows)))
        return
    keep_awake()
    failures = []
    for n, (name, manifest, seed, extra) in enumerate(rows):
        if name in records():
            print("skip %s (it has its record)" % name, flush=True)
            continue
        print("=== run %d of %d: %s  (%s)" % (n + 1, len(rows), name, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        step(failures, name, run_mip, {**v2_config(manifest, name, seed), **FAST, **extra, "env": environment()})
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
