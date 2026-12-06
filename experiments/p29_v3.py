"""P29: a candidate for a third recipe, "v3" = v2 with three changes, a check of it, and its clean test.

The three changes come from the screenings of 5 and 6 Dec 2026 (P27, a third computer, three seeds on Tiles101 and Rock035):
  1. The first layer of grids has twice the resolution for the pairs from 2 on (mip levels 4 and smaller): "fine_from": 2.
     In v2 mip level 4 is about 2 dB below RTXNTC; with this change it was 3 to 11 dB higher. File: +0.075 bpp.
  2. The decoder of mip levels 2 and smaller is 96,64,32 and not 64,48,32 ("hidden_far"). Levels 2 to 5 were 0.3 to 0.8 dB
     higher. File: +0.02 bpp. One decode of such a level then costs 12,288 multiplies and not 7,424; levels 0 and 1,
     which are 94% of the texels of a chain, do not change.
  3. The training runs with TF32 arithmetic on a CUDA GPU ("tf32"): 16% shorter, no loss found.
Everything else is the frozen v2 of experiments/p20_reserves.py. The fast training loop of P23 is used (same result as
the frozen loop by the seed test of P23, and reproduced on a second GPU in P27).
No shader reads a v3 file yet: fine_from is in the Python codec and its file format only.

Usage, from the repo root (records in the file that NTC_RUNS names):
  p29_v3.py dev          step 1: the candidate on the eight development materials (seed 0; seeds 1 and 2 on Tiles101
                         and Rock035). About 40 minutes on an RTX 4080.
  p29_v3.py devreport    the candidate against v2 on the eight, and the verdict by the rule below
  p29_v3.py holdout      step 2, only after the verdict "accepted" and a go from the author: v3 with seeds 0, 1, 2 and v2 (fast
                         loop, seed 0) on the 30 materials of textures/holdout2/selection.json. About 6 hours.
  p29_v3.py plan         which runs have their record

RULE 1, the development check, fixed before its first run (6 Dec 2026). v2 here = the fast-loop runs of the PC:
p23_<m>_a3 with three seeds on Tiles101 and Rock035, p24_<key>_n64-48-32_f64-48-32 (seed 0) on the six others. The
candidate is accepted as v3, with no further change, if all of these hold on the eight materials:
  a. Level 0, candidate minus v2: the median is not below -0.10 dB, and no material is below -0.30 dB.
  b. Level 4, candidate minus v2: above zero on at least 7 of the 8, and the median is +2.0 dB or more.
  c. Every run is scored from its files, the file bits equal the computed bits (within the last byte), and the file is
     at most 4.70 bpp.
If one fails, the candidate is NOT changed and run again: the result is reported, and the author decides.

RULE 2, the clean test, fixed now, before any run of codec A on the second held-out set:
  - The set: the 30 picks of textures/holdout2/selection.json. Their ASTC and RTXNTC baselines exist (P28); nobody has
    read them. No setting of v3 changes after the first run on these materials. The report runs one time.
  - Primary outcome: v3 minus RTXNTC (INT8 weights) at level 0, at v3's chain memory, RTXNTC on a straight line between
    its two nearest rates; mean of three seeds per material; over the 30: median, mean, and the count above, below and
    level (under 0.2 dB). A win = median and mean both above +0.2 dB and more materials above than below; level = the
    median between -0.2 and +0.2 dB; a loss = the median below -0.2 dB; everything else is called mixed.
  - Second outcome, the reason for v3: the same difference at mip level 4: median, mean and count above.
  - Also reported: levels 0 to 5 above RTXNTC (of 180), v3 against ASTC (the best of 540 mixes of five layouts) at equal
    memory and the ASTC memory for v3's quality, and v3 minus v2 on the same materials.
"""
import json
import os
import sys
import time

from p17_bench30 import environment, keep_awake, step
from p20_reserves import v2_config

from ntc.mip_run import run_mip

RECORD_FILES = ["results/runs.jsonl", "results/runs_pc.jsonl", "results/runs_friend.jsonl"]
FAST = {"fast": True, "fast_adam": True, "fast_graph": True}
V3 = {"layers": [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4, "blend": False, "fine_from": 2},
                 {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}],
      "hidden_far": [96, 64, 32], "tf32": True}
# key of the run names -> folder in textures/, and the v2 runs of the PC it is compared with
DEV = {"tiles101": ("acg_tiles101", ["p23_tiles101_a3", "p23_tiles101_a3_seed1", "p23_tiles101_a3_seed2"]),
       "rock035": ("acg_rock035", ["p23_rock035_a3", "p23_rock035_a3_seed1", "p23_rock035_a3_seed2"]),
       "hutong2k": ("hutong_wall", ["p24_hutong2k_n64-48-32_f64-48-32"]),
       "ground054": ("acg_ground054", ["p24_ground054_n64-48-32_f64-48-32"]),
       "woodfloor051": ("acg_woodfloor051", ["p24_woodfloor051_n64-48-32_f64-48-32"]),
       "fabric061": ("acg_fabric061", ["p24_fabric061_n64-48-32_f64-48-32"]),
       "bark012": ("acg_bark012", ["p24_bark012_n64-48-32_f64-48-32"]),
       "standin2k": ("standin_bricks", ["p24_standin2k_n64-48-32_f64-48-32"])}
THREE_SEEDS = ("tiles101", "rock035")
LIMITS = {"level0_median": -0.10, "level0_least": -0.30, "level4_above": 7, "level4_median": 2.0, "bpp": 4.70}


def seed_part(seed):
    return "_seed%d" % seed if seed else ""


def records():
    out = {}
    for path in sorted(set(RECORD_FILES + [os.environ.get("NTC_RUNS", "results/runs.jsonl")])):
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    out[r["name"]] = r
    return out


def dev_runs():
    return [("p29_%s_v3%s" % (key, seed_part(s)), "textures/%s/material.json" % DEV[key][0], s)
            for key in DEV for s in ((0, 1, 2) if key in THREE_SEEDS else (0,))]


def holdout_runs():
    picks = json.load(open("textures/holdout2/selection.json"))["picks"]
    rows = []
    for seed in (0, 1, 2):                                   # seed is the outer loop: a complete one-seed set comes first
        for asset in picks:
            manifest = "textures/acg_%s/material.json" % asset.lower()
            rows.append(("p29_%s_v3%s" % (asset.lower(), seed_part(seed)), manifest, seed, V3))
            if seed == 0:
                rows.append(("p29_%s_v2" % asset.lower(), manifest, 0, {}))
    return rows


def psnr(r):
    return [m["psnr_all"] for m in r["mips"]]


def mean_levels(runs):
    return [sum(psnr(r)[k] for r in runs) / len(runs) for k in range(6)]


def dev_report():
    """Returns True if the candidate is accepted by RULE 1, False if not, None if runs are missing."""
    recs = records()
    rows, missing = [], []
    for key, (_, v2_names) in DEV.items():
        mine = ["p29_%s_v3%s" % (key, seed_part(s)) for s in ((0, 1, 2) if key in THREE_SEEDS else (0,))]
        absent = [n for n in mine + v2_names if n not in recs]
        if absent:
            missing += absent
            continue
        a, b = [recs[n] for n in mine], [recs[n] for n in v2_names]
        rows.append((key, mean_levels(a), mean_levels(b), a, b))
    if missing:
        print("no record yet: " + ", ".join(missing))
    if not rows:
        return None
    print("candidate v3 against v2 on the development materials (levels 0 to 5, dB; v3 minus v2)")
    for key, a, b, ra, rb in rows:
        print("  %-13s v3 %s  %.3f bpp  %3.0f s (%d seed%s)" % (key, " ".join("%6.2f" % v for v in a), ra[0]["bpp"],
                                                                sum(r["seconds"] for r in ra) / len(ra), len(ra), "" if len(ra) == 1 else "s"))
        print("  %-13s v2 %s  %.3f bpp  %3.0f s" % ("", " ".join("%6.2f" % v for v in b), rb[0]["bpp"], sum(r["seconds"] for r in rb) / len(rb)))
        print("  %-13s    %s" % ("", " ".join("%+6.2f" % (x - y) for x, y in zip(a, b))))
    if missing:
        return None
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2  # noqa: E731
    d0 = [a[0] - b[0] for _, a, b, _, _ in rows]
    d4 = [a[4] - b[4] for _, a, b, _, _ in rows]
    runs = [r for _, _, _, ra, _ in rows for r in ra]
    a_ok = med(d0) >= LIMITS["level0_median"] and min(d0) >= LIMITS["level0_least"]
    b_ok = sum(d > 0 for d in d4) >= LIMITS["level4_above"] and med(d4) >= LIMITS["level4_median"]
    c_ok = all("measured_from" in r and 0 <= r["bits"] - r["computed_bits"] < 8 and r["bpp"] <= LIMITS["bpp"] for r in runs)
    print("a. level 0: median %+.2f dB (limit %+.2f), least %+.2f dB (limit %+.2f): %s" % (
        med(d0), LIMITS["level0_median"], min(d0), LIMITS["level0_least"], "yes" if a_ok else "NO"))
    print("b. level 4: above v2 on %d of %d (limit %d), median %+.2f dB (limit %+.2f): %s" % (
        sum(d > 0 for d in d4), len(d4), LIMITS["level4_above"], med(d4), LIMITS["level4_median"], "yes" if b_ok else "NO"))
    print("c. scored from files, file bits = computed bits, at most %.2f bpp (%.3f): %s" % (LIMITS["bpp"], max(r["bpp"] for r in runs), "yes" if c_ok else "NO"))
    verdict = a_ok and b_ok and c_ok
    print("verdict: %s" % ("accepted: this candidate is v3" if verdict else "NOT accepted: no change and no second run; report and stop"))
    return verdict


def run_list(rows):
    keep_awake()
    failures = []
    for n, row in enumerate(rows):
        name, manifest, seed = row[0], row[1], row[2]
        extra = row[3] if len(row) > 3 else V3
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
        for label, rows in (("dev", dev_runs()), ("holdout", holdout_runs())):
            print("%-8s %d of %d runs have their record" % (label, sum(r[0] in recs for r in rows), len(rows)))
    elif what == "devreport":
        dev_report()
    elif what == "dev":
        failures = run_list(dev_runs())
        dev_report()
        sys.exit(1 if failures else 0)
    elif what == "holdout":
        if dev_report() is not True:
            raise SystemExit("the development check is not complete or not accepted: the clean test does not start")
        sys.exit(1 if run_list(holdout_runs()) else 0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
