"""P31: two arms after v3 with the decode cost of v2 at the small mip levels, a check of them, and their clean test.

Why: P30 timed the v3 decoder in Metal. The decoder 96,64,32 that v3 and v3s use for mip levels 2 and smaller costs
1.75 times more per texel than v2's 64,48,32 (M5 Pro, level 2: 5.34 against 3.05 ns), and scenes that decode those
levels for each pixel are 1.7 to 1.9 times slower than with v2 (plane 75 against 42 ms; iPhone wall12 +52%). That
decoder gave 0.3 to 0.8 dB at levels 2 to 5 in the screening of P27. The finer grids of v3, which lift mip level 4 by
several dB, add no multiplies. So the two arms keep the finer grids and go back to v2's decoder for the small levels:

  v3c   v3 with the decoder 64,48,32 for every level: the multiplies of v2 (7,424) at every level.
  v3sc  v3s with the decoder 64,48,32 for mip levels 2 and smaller: 4,416 multiplies at levels 0 and 1, 7,424 below.
Everything else is v3 of experiments/p29_v3.py: the grids with fine_from 2, the fast loop of P23, TF32.
Both arms and all rules below were fixed on 6 Dec 2026, before any run of them and before the result of the clean
test of v3 (P29) was read.

Usage, from the repo root (records in the file that NTC_RUNS names):
  p31_v3c.py dev          job B: both arms on the eight development materials, with the seeds of P29 (seed 0; seeds 1
                          and 2 on Tiles101 and Rock035). 24 runs, about 80 minutes on an RTX 4080. Then the verdicts.
  p31_v3c.py devreport    the verdicts again, from the records
  p31_v3c.py holdout      job C, only after `dev`: every accepted arm and v3 with seeds 0, 1, 2, and v2 (fast loop,
                          seed 0), on the 30 picks of textures/holdout3/selection.json. Up to 300 runs, about 16 hours.
                          It starts only if the baselines of every pick are there (job A).
  p31_v3c.py plan         which runs have their record

RULE B, the development check, for each arm on its own. The parent of v3c is v3 and the parent of v3sc is v3s: the
records p29_<key>_<parent>[_seedN] of the PC. v2 = the v2 records of RULE 1 of P29. An arm is accepted for the clean
test, with no further change, if all of these hold on the eight materials:
  a. Level 0, arm minus parent: the median is not below -0.10 dB, and no material is below -0.30 dB. (Levels 0 and 1
     have the same grids and the same decoder as the parent, so a larger difference means a fault.)
  b. Level 4, arm minus v2: above zero on at least 7 of the 8, and the median is +2.0 dB or more. (The reason for the
     finer grids must still be there with the smaller decoder.)
  c. Every run is scored from its files, the file bits equal the computed bits (within the last byte), and the file is
     at most 4.70 bpp.
Reported with no limit: levels 2 to 5, arm minus parent. This is the price of the smaller decoder.
If one of a. to c. fails, the arm is NOT changed and run again: it is left out of the clean test.

RULE C, the clean test, fixed now, before any run of codec A on the third held-out set:
  - The set: the 30 picks of textures/holdout3/selection.json (scripts/select_holdout3.py, drawn before any run). Its
    ASTC and RTXNTC baselines are made first (experiments/p28_holdout2_baselines.py with SET=holdout3) and nobody reads
    them before the report. No setting of an arm changes after the first run on these materials.
  - For each accepted arm, the primary outcome: arm minus RTXNTC (INT8 weights) at level 0, at the arm's chain memory,
    RTXNTC on a straight line between its two nearest rates; mean of three seeds per material; over the 30: median,
    mean, and the count above, below and level (under 0.2 dB). The words are those of RULE 2 of P29: a win = median and
    mean both above +0.2 dB and more materials above than below; level = the median between -0.2 and +0.2 dB; a loss =
    the median below -0.2 dB; everything else is called mixed.
  - Second outcome: the same difference at mip level 4.
  - Third outcome, the price of the smaller decoder: arm minus v3 at levels 0 to 5 (median and mean per level), and
    v3sc minus v3c at level 0 (the price of the smaller decoder of levels 0 and 1).
  - v3 runs with three seeds on the same materials. Its difference to RTXNTC is reported in the same way: it is a
    second clean test of v3. v2 runs with seed 0, as in P29.
  - Also reported: levels 0 to 5 above RTXNTC, each codec against ASTC (the best of 540 mixes of five layouts).
  - The report (scripts/holdout3_report.py) runs one time, when every record is there. All arms are reported in it,
    whatever the result of each.
"""
import json
import os
import sys
import time

from p17_bench30 import environment, keep_awake, step
from p20_reserves import ASTC_ENCODES, RATES, v2_config
from p29_v3 import ARMS as P29_ARMS
from p29_v3 import DEV, FAST, THREE_SEEDS, V3, dev_names, mean_levels, psnr, records, seed_part

from ntc.mip_run import run_mip

V3C = {k: v for k, v in V3.items() if k != "hidden_far"}       # the far decoder is then cfg["hidden"] of v2: 64,48,32
ARMS = {"v3c": V3C, "v3sc": {**V3C, "hidden": [48, 32, 24], "hidden_far": [64, 48, 32]}}
PARENT = {"v3c": "v3", "v3sc": "v3s"}
LIMITS = {"level0_median": -0.10, "level0_least": -0.30, "level4_above": 7, "level4_median": 2.0, "bpp": 4.70}
SELECTION = "textures/holdout3/selection.json"


def my_names(arm, key):
    return ["p31_%s_%s%s" % (key, arm, seed_part(s)) for s in ((0, 1, 2) if key in THREE_SEEDS else (0,))]


def dev_runs():
    return [("p31_%s_%s%s" % (key, arm, seed_part(s)), "textures/%s/material.json" % DEV[key][0], s, ARMS[arm])
            for arm in ARMS for key in DEV for s in ((0, 1, 2) if key in THREE_SEEDS else (0,))]


def dev_report(arm):
    """One arm by RULE B. True, False, or None if runs are missing."""
    recs, parent = records(), PARENT[arm]
    rows, missing, files_ok = [], [], True
    for key in DEV:
        mine, theirs, v2 = my_names(arm, key), dev_names(parent, key), DEV[key][1]
        gone = [n for n in mine + theirs + v2 if n not in recs]
        if gone:
            missing += gone
            continue
        a, b, c = mean_levels([recs[n] for n in mine]), mean_levels([recs[n] for n in theirs]), mean_levels([recs[n] for n in v2])
        for n in mine:
            r = recs[n]
            files_ok &= "measured_from" in r and 0 <= r["bits"] - r["computed_bits"] < 8 and r["bpp"] <= LIMITS["bpp"]
        rows.append((key, a, [x - y for x, y in zip(a, b)], a[4] - c[4], recs[mine[0]]["bpp"], recs[mine[0]]["seconds"]))
    print("\n%s against its parent %s on the development materials (levels 0 to 5, dB; arm minus parent), and level 4 minus v2" % (arm, parent))
    for key, a, d, d4, bpp, seconds in rows:
        print("  %-13s %s  %.3f bpp  %.0f s" % (key, "  ".join("%5.2f" % x for x in a), bpp, seconds))
        print("  %-13s %s  level 4 minus v2 %+.2f" % ("", "  ".join("%+5.2f" % x for x in d), d4))
    if missing:
        print("runs with no record yet: %s" % ", ".join(sorted(set(missing))[:8]) + (" ..." if len(set(missing)) > 8 else ""))
        return None
    med = lambda v: sorted(v)[len(v) // 2 - 1] / 2 + sorted(v)[len(v) // 2] / 2  # noqa: E731  eight values
    d0, d4 = [r[2][0] for r in rows], [r[3] for r in rows]
    a_ok = med(d0) >= LIMITS["level0_median"] and min(d0) >= LIMITS["level0_least"]
    b_ok = sum(x > 0 for x in d4) >= LIMITS["level4_above"] and med(d4) >= LIMITS["level4_median"]
    yes = lambda ok: "yes" if ok else "NO"  # noqa: E731
    print("a. level 0 minus %s: median %+.2f dB (limit %+.2f), least %+.2f dB (limit %+.2f): %s" % (
        parent, med(d0), LIMITS["level0_median"], min(d0), LIMITS["level0_least"], yes(a_ok)))
    print("b. level 4 minus v2: above on %d of 8 (at least %d), median %+.2f dB (at least %+.1f): %s" % (
        sum(x > 0 for x in d4), LIMITS["level4_above"], med(d4), LIMITS["level4_median"], yes(b_ok)))
    print("c. scored from files, file bits = computed bits, at most %.2f bpp: %s" % (LIMITS["bpp"], yes(files_ok)))
    print("   levels 2 to 5 minus %s, median: %s (no limit: the price of the smaller decoder)" % (
        parent, " ".join("%+.2f" % med([r[2][k] for r in rows]) for k in (2, 3, 4, 5))))
    ok = a_ok and b_ok and files_ok
    print("verdict for %s: %s" % (arm, "accepted: it goes into the clean test" if ok else "NOT accepted: it is left out of the clean test"))
    return ok


def holdout_runs(arms):
    picks = json.load(open(SELECTION))["picks"]
    rows = []
    for seed in (0, 1, 2):                                   # seed is the outer loop: a complete one-seed set comes first
        for asset in picks:
            manifest = "textures/acg_%s/material.json" % asset.lower()
            for arm in list(arms) + ["v3"]:
                rows.append(("p31_%s_%s%s" % (asset.lower(), arm, seed_part(seed)), manifest, seed, ARMS[arm] if arm in ARMS else P29_ARMS[arm]))
            if seed == 0:
                rows.append(("p31_%s_v2" % asset.lower(), manifest, 0, {}))
    return rows


def baselines_missing():
    """Picks whose baselines are not complete. Counts only: no value is read."""
    picks = json.load(open(SELECTION))["picks"]
    lines = lambda path: [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []  # noqa: E731
    astc, ntc = {}, set()
    for r in lines("results/astc_layout_runs.jsonl"):
        astc[r["material"]] = astc.get(r["material"], 0) + 1
    for r in lines("results/rtxntc_int8_runs.jsonl"):
        ntc.add(r["name"])
    out = []
    for asset in picks:
        material = "acg_" + asset.lower()
        if astc.get(material, 0) < ASTC_ENCODES or sum("rtxntc_%s_b%g_seed1" % (material, rate) in ntc for rate in RATES) < len(RATES):
            out.append(asset)
    return out


def run_list(rows):
    keep_awake()
    failures = []
    for n, (name, manifest, seed, extra) in enumerate(rows):
        if name in records():
            print("skip %s (it has its record)" % name, flush=True)
            continue
        print("=== run %d of %d: %s  (%s)" % (n + 1, len(rows), name, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        step(failures, name, run_mip, {**v2_config(manifest, name, seed), **FAST, **extra, "env": environment()})
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    return failures


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "plan":
        recs = records()
        rows = dev_runs()
        print("dev      %d of %d runs have their record" % (sum(r[0] in recs for r in rows), len(rows)))
        if os.path.exists(SELECTION):
            rows = holdout_runs(list(ARMS))
            print("holdout  %d of %d runs have their record (if both arms are accepted)" % (sum(r[0] in recs for r in rows), len(rows)))
            print("baselines of the third set: %d of 30 picks complete" % (30 - len(baselines_missing())))
    elif what == "devreport":
        for arm in ARMS:
            dev_report(arm)
    elif what == "dev":
        failures = run_list(dev_runs())
        for arm in ARMS:
            dev_report(arm)
        sys.exit(1 if failures else 0)
    elif what == "holdout":
        arms = [arm for arm in ARMS if dev_report(arm) is True]
        print("arms of the clean test: %s, and v3 and v2 for comparison" % (" ".join(arms) or "none"), flush=True)
        if not arms:
            raise SystemExit("no arm is accepted: the clean test does not start, and the third set stays unused")
        gone = baselines_missing()
        if gone:
            raise SystemExit("the baselines of %d picks are not complete (%s ...): the clean test does not start" % (len(gone), ", ".join(gone[:3])))
        sys.exit(1 if run_list(holdout_runs(arms)) else 0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
