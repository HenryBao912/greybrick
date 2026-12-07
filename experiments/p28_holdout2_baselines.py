"""P28: the baselines of the second held-out set (textures/holdout2/selection.json): ASTC and RTXNTC, and nothing else.

Why now: a recipe that comes after v2 needs a clean test on materials that no run has touched. The largest part of
that test does not depend on our codec: ASTC -exhaustive in five layouts (CPU) and RTXNTC at six rates (GPU) on each
material. They can be made before the recipe exists.

The rule, fixed with the selection file (6 Dec 2026):
  - Codec A does NOT run on these materials until a recipe is frozen and its measure is written down and committed.
  - Until then nobody builds a table or a comparison from the records of this script, and no choice about codec A is
    made with them. They are inputs of a later report, not results.
  - The settings are the ones of the clean test P20: experiments/p18_astc_layouts.py (nine textures, six block sizes,
    levels 0 to 5) and scripts/rtxntc_compare.py --int8 --keep-files (six rates, seed 1, 100,000 steps, our mip chain).

Usage, from the repo root (first: python scripts/select_holdout2.py fetch):
  p28_holdout2_baselines.py           every pick, in the order of the selection file
  p28_holdout2_baselines.py plan      which steps have their records. Runs nothing.
Env: SET names the selection: holdout2 (the default) or holdout3 (the third set, scripts/select_holdout3.py, drawn on
7 Dec 2026 for P31; the same rule holds for it: codec A does not run on it before its recipes and measure are fixed
and committed, and nobody reads these records before the report of that test).
Env: SKIP (any of "astc", "rtxntc") leaves a step out, so that two computers share the work: the Mac runs ASTC
(SKIP=rtxntc), the PC runs RTXNTC (SKIP=astc, with NTC_CLI = the path of ntc-cli).
Records: results/astc_layout_runs.jsonl and results/rtxntc_int8_runs.jsonl. Resumable.
"""
import json
import os
import sys
import time

from p17_bench30 import keep_awake, step
from p20_reserves import ASTC_ENCODES, RATES, astc_layouts, rtxntc

SET = os.environ.get("SET", "holdout2")
if SET not in ("holdout2", "holdout3"):
    raise SystemExit("SET must be holdout2 or holdout3")
SELECTION = "textures/%s/selection.json" % SET


def lines(path):
    return [json.loads(line) for line in open(path) if line.strip()] if os.path.exists(path) else []


def counts():
    astc = {}
    for r in lines("results/astc_layout_runs.jsonl"):
        astc[r["material"]] = astc.get(r["material"], 0) + 1
    ntc = {r["name"] for r in lines("results/rtxntc_int8_runs.jsonl")}
    return astc, ntc


def main():
    picks = json.load(open(SELECTION))["picks"]
    skip = os.environ.get("SKIP", "").split()
    astc, ntc = counts()
    rates_done = lambda material: sum("rtxntc_%s_b%g_seed1" % (material, rate) in ntc for rate in RATES)  # noqa: E731
    if sys.argv[1:] == ["plan"]:
        for asset in picks:
            material = "acg_" + asset.lower()
            print("%-22s astc %2d of %d   rtxntc %d of %d" % (asset, astc.get(material, 0), ASTC_ENCODES, rates_done(material), len(RATES)))
        return
    for asset in picks:                                      # every input must be there before the first run
        manifest = "textures/acg_%s/material.json" % asset.lower()
        maps = [m["file"] for m in json.load(open(manifest))["maps"].values()]
        absent = [f for f in maps if not os.path.exists(os.path.join(os.path.dirname(manifest), f))]
        if absent:
            raise SystemExit("%s: no file %s. Run scripts/select_%s.py fetch." % (asset, ", ".join(absent), SET))
    tool = os.environ.get("NTC_CLI")
    if "rtxntc" not in skip and not tool:
        raise SystemExit("NTC_CLI is not set: give the path of ntc-cli, or leave RTXNTC out with SKIP=rtxntc")
    keep_awake()
    failures = []
    for n, asset in enumerate(picks):
        material = "acg_" + asset.lower()
        print("=== %d of %d: %s  (%s)" % (n + 1, len(picks), asset, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        if "astc" not in skip and astc.get(material, 0) < ASTC_ENCODES:
            step(failures, "ASTC of " + material, astc_layouts, material)
        if "rtxntc" not in skip and rates_done(material) < len(RATES):
            step(failures, "RTXNTC of " + material, rtxntc, tool, material)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
