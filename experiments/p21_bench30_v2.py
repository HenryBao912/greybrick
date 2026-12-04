"""P21: codec A v2 on the 30 benchmark materials (the "picks" of textures/bench30/selection.json).

This is NOT a clean test. The benchmark results of the headline recipe on these 30 materials were known when v2 was
designed. v2 itself was tuned on the eight development materials only (P19), and its clean test is the one on the reserve
materials (P20, experiments/p20_reserves.py). The numbers of this file say how v2 does on the benchmark set, with that limit.

The recipe is exactly the frozen v2 of experiments/p20_reserves.py: codec_a_v2 is imported from that file, with its V2,
V2_LAYERS, V2_BATCH (65,536 texels per step) and SAVE_V2_FILES (the files go to out/<name>/ and the record is scored from
the files). This file sets nothing of the recipe.

Nothing else runs here, because the records of the other methods on these 30 materials exist already: the headline recipe
with three seeds (experiments/p17_bench30.py), ASTC with five texture layouts (experiments/p18_astc_layouts.py) and RTXNTC
with the INT8 score (scripts/rtxntc_compare.py --int8).

Usage, from the repo root:
  p21_bench30_v2.py               every material, in the order of the selection file
  p21_bench30_v2.py ASSET...      only these (ambientCG ids, for example Tiles101)
  p21_bench30_v2.py plan          print how many runs of each seed have their record. Runs nothing.

The seed is the outer loop: all materials with seed 0, then all with seed 1, then all with seed 2. Thus a complete set
with one seed exists after a third of the time, and the run can stop there.
Names: p21_<id>_v2 for seed 0, p21_<id>_v2_seed<N> for the other seeds.
Env: SEEDS (default "0 1 2"). Records go to the file that NTC_RUNS names (ntc/run.py; default results/runs.jsonl).
Resumable: a run whose name is in results/runs.jsonl, in results/runs_pc.jsonl or in the NTC_RUNS file is not made again.
A run that fails is printed and listed, the driver goes on, and its exit code is 1.

The outcome, fixed before the first run: codec A v2 minus RTXNTC (INT8 weights) at level 0, at v2's chain memory, RTXNTC
on a straight line between two rates, on the 30 picks: median, mean, and the counts above, below and level (0.2 dB).
It is the measure of P20. No setting changes after the first run.
"""
import json
import os
import sys
import time

from p17_bench30 import environment, keep_awake, step
from p20_reserves import SAVE_V2_FILES, V2_BATCH, codec_a_v2, names_done

sys.path.insert(0, ".")
from ntc.run import RUNS  # noqa: E402

SELECTION = "textures/bench30/selection.json"


def run_name(asset, seed):
    return "p21_%s_v2%s" % (asset.lower(), "_seed%d" % seed if seed else "")


def manifest_of(asset):
    return "textures/acg_%s/material.json" % asset.lower()


def plan(assets, seeds):
    done = names_done()
    print("V2_BATCH = %s, SAVE_V2_FILES = %s, %d materials, seeds %s" % (V2_BATCH, SAVE_V2_FILES, len(assets), seeds))
    for seed in seeds:
        absent = [a for a in assets if run_name(a, seed) not in done]
        print("seed %d: %d of %d done%s" % (seed, len(assets) - len(absent), len(assets),
                                           "; not done: " + ", ".join(absent) if absent and len(absent) < len(assets) else ""))


def main():
    args = sys.argv[1:]
    seeds = [int(s) for s in os.environ.get("SEEDS", "0 1 2").split()]
    picks = json.load(open(SELECTION))["picks"]
    if args == ["plan"]:
        plan(picks, seeds)
        return
    unknown = [a for a in args if a not in picks]
    if unknown:
        raise SystemExit('not one of the "picks" of %s: %s' % (SELECTION, ", ".join(unknown)))
    assets = args or picks
    for asset in assets:                                     # every input must be there before the first run
        manifest = manifest_of(asset)
        if not os.path.exists(manifest):
            raise SystemExit("%s: no file %s. Run scripts/fetch_assets.py." % (asset, manifest))
        maps = [m["file"] for m in json.load(open(manifest))["maps"].values()]
        absent = [f for f in maps if not os.path.exists(os.path.join(os.path.dirname(manifest), f))]
        if absent:
            raise SystemExit("%s: no file %s. Run scripts/fetch_assets.py." % (asset, ", ".join(absent)))
    if V2_BATCH is None:
        raise SystemExit("V2_BATCH of experiments/p20_reserves.py is not fixed.")
    print("device: %s   records: %s   seeds: %s   V2_BATCH = %s, SAVE_V2_FILES = %s" % (
        environment(), RUNS, seeds, V2_BATCH, SAVE_V2_FILES), flush=True)
    keep_awake()
    failures = []
    for seed in seeds:
        for n, asset in enumerate(assets):
            name = run_name(asset, seed)
            print("=== seed %d, %d of %d: %s  (%s)" % (seed, n + 1, len(assets), asset, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
            if name in names_done():
                print("skip", name, "(it has its record)", flush=True)
                continue
            step(failures, name, codec_a_v2, manifest_of(asset), name, seed)
        absent = [a for a in assets if run_name(a, seed) not in names_done()]
        print("=== seed %d: %d of %d have their record  (%s)" % (
            seed, len(assets) - len(absent), len(assets), time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
