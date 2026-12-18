"""P41: does more training weight on the normal (and on roughness) make v3c better in the lit picture of a smooth material?

Why: in P39 v3c was worse than a smaller Basis mix on WoodFloor051. P40 found the cause: in the mirror highlight the
error is in the normal and in roughness, where v3c has the larger errors, while its color is better than the rival's.
The training gives each of the eight channels the same weight. cfg["map_weights"] (ntc/mip_run.py, new) changes that.
It moves error between the maps. It cannot raise the PSNR over all channels, which equal weights already aim at.

The runs: the v3c recipe, 2048x2048, seed 0, 96,000 steps, the plain training loop on this Mac.
  w1     every map weighs 1 (v3c). Rock035: the file of P34 (r2376, the same loop). WoodFloor051: trained here.
  n2     the normal weighs 2
  nr2    the normal and roughness weigh 2
  WoodFloor051 is the test. Rock035 is the control: a rough material, where v3c won in P39 (1.97x).

THE PICTURE is the one of experiments/p39_flip.py, not changed (score = mean FLIP of five lit cases, level 0).
Tiles101 is not used: P40 found that its score mostly tests the last 8-bit step of the normal.

THE RULE, written on 16 Dec 2026 before any run with a map weight. Lower scores are better.
  The line on WoodFloor051 is 0.02421, the best score that any Basis mix has there at equal download (P39, the search
  went through all of that band). The v3c file of P39 has 0.02696.
  For each of n2 and nr2:
    WORKS     WoodFloor051 is below 0.02421, so no Basis mix of at most 1.01 times the size matches it, and Rock035 is at
              most 2% above its w1.
    HELPS     not WORKS, but WoodFloor051 is at least 5% below its w1, and Rock035 is at most 2% above its w1.
    NO        every other case.
  5% and 2% come from the noise, measured before this rule on files that existed: the score moves by up to 1.5%
  between three seeds and two machines on Rock035, and by up to 4.8% between three seeds on Tiles101.
  After WORKS: the same weights on all eight development materials, as a plan for Henry. After HELPS or NO: no more runs
  of this idea without a new plan. If both versions hold, the one with the lower score on WoodFloor051 is named.
  Also reported, whatever they show: PSNR of each map and of all maps at level 0, PSNR of levels 1 to 5, each light
  case, the normal angle, the size.
  The limits: two development materials and one seed, chosen after P39 was seen. WORKS here is a reason for a next
  test and no claim. The clean tests against RTXNTC are by PSNR, so this would be an option next to v3c, not a new v3c.

THE CHECK. The w1 run of WoodFloor051 must be within 0.15 dB of the record of P36c at level 0 (p0020, 46.83 dB), and
each decode within 0.01 dB of its own record.

WHAT I EXPECT (guesses, written before the runs). n2 is 2% to 6% below w1 on WoodFloor051 and nr2 is 4% to 10% below, so
HELPS is the most likely word for nr2 and NO for n2; WORKS is possible for nr2 and less likely than not. On Rock035 both
are 0% to 4% below w1. The PSNR of all maps falls by 0.1 to 0.5 dB.

Added on 17 Dec 2026 after the runs (r2573 to r2577; the table is results/figures/map_weights_table.md, made one time):
  The words: n2 NO, nr2 NO. On WoodFloor051 both are better (n2 -3.8%, nr2 -7.8%), and nr2 (0.02485) does not reach the
  line of 0.02421. On Rock035 both are worse (n2 +3.9%, nr2 +3.0%), above the limit of 2%. The check passed (-0.01 dB).
  By the rule there are no more runs of this idea without a new plan.
  Guesses. Right: the sizes on WoodFloor051, and NO for n2. Wrong: the word for nr2 (the guess was HELPS), and Rock035
  (the guess was 0% to 4% better). There the color lost 1.6 to 1.7 dB and the normal got only 0.35 to 0.39 dB.

Usage, from the repo root (Mac):
  p41_map_weights.py train     the five runs, one after the other (about 34 minutes each); a file that is there is skipped
  p41_map_weights.py table     the scores and the words; writes results/figures/map_weights_table.md
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ".")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

ONE = {"color": 1, "normal": 1, "roughness": 1, "ao": 1}
WEIGHTS = {"w1": None, "n2": {**ONE, "normal": 2}, "nr2": {**ONE, "normal": 2, "roughness": 2}}
RUNS = [("acg_woodfloor051", "w1"), ("acg_woodfloor051", "nr2"), ("acg_rock035", "nr2"), ("acg_woodfloor051", "n2"), ("acg_rock035", "n2")]
LINE, HELPS, CONTROL, SAME = 0.02421, 0.05, 0.02, 0.15
RECORDS, TABLE = "results/runs.jsonl", "results/figures/map_weights_table.md"


def name_of(material, arm):
    return "p34_rock035_v3c" if (material, arm) == ("acg_rock035", "w1") else "p41_%s_%s" % (material.replace("acg_", ""), arm)


def train():
    from ntc import presets
    from ntc.mip_run import run_mip
    for material, arm in RUNS:
        name = name_of(material, arm)
        if os.path.exists(os.path.join("out", name, "header.json")):
            print("skip %s: it is there" % name, flush=True)
            continue
        run_mip({**presets.recipe("v3c", cuda=False), "name": name, "material": "textures/%s/material.json" % material, "size": None, "seed": 0,
                 "map_weights": WEIGHTS[arm], "save_folder": "out/" + name})


def table():
    import p39_flip as p39
    records = [json.loads(x) for x in open(RECORDS)]
    rows = {}
    for material in ("acg_woodfloor051", "acg_rock035"):
        ref = p39.reference(material)[0]
        scene = p39.Scene(ref)
        for arm in WEIGHTS:
            name = name_of(material, arm)
            found = [r for r in records if r.get("name") == name]
            assert len(found) == 1, "%s has %d records, one is expected" % (name, len(found))
            rec = found[0]
            assert (rec["config"].get("map_weights") or None) == WEIGHTS[arm], name
            errors = scene.errors(p39.decode_v3c("out/" + name, rec, ref)[0])       # checks the decode against its record
            rows[material, arm] = {"rec": rec, "errors": errors, "score": sum(errors) / len(errors)}
    pod = [r for r in map(json.loads, open("results/runs_pod.jsonl")) if r.get("name") == "p36c_woodfloor051_v3c"][-1]
    gap = rows["acg_woodfloor051", "w1"]["rec"]["psnr_all"] - pod["psnr_all"]
    out = ["# More training weight on the normal and on roughness (P41)", "",
           "The score is the mean FLIP of five lit cases at level 0 (`experiments/p39_flip.py`), lower is better. The rule: `experiments/p41_map_weights.py`.", "",
           "| material | weights | record | score | against w1 | " + " | ".join("case %d" % k for k in range(1, 6)) + " | bpp | PSNR all | color | normal | roughness | AO | normal angle | PSNR of levels 1 to 5 |",
           "|" + "---|" * 18]
    for (material, arm), r in rows.items():
        rec, base = r["rec"], rows[material, "w1"]["score"]
        out.append("| %s | %s | %s | %.5f | %+.1f%% | %s | %.3f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f deg | %s |" % (
            p39.name(material), arm, rec["run_id"], r["score"], 100 * (r["score"] / base - 1), " | ".join("%.5f" % e for e in r["errors"]), rec["bpp"],
            rec["psnr_all"], rec["psnr_color"], rec["psnr_normal"], rec["psnr_roughness"], rec["psnr_ao"], rec["normal_angle_deg"],
            " ".join("%.2f" % m["psnr_all"] for m in rec["mips"][1:])))
    out += ["", "The check: w1 of WoodFloor051 is %+.2f dB from the record %s of P36c (the limit is %.2f dB): %s." % (
        gap, pod["run_id"], SAME, "passed" if abs(gap) <= SAME else "FAILS"), "", "## The rule", "",
        "The line on WoodFloor051 is %.5f, the best Basis score at equal download (P39)." % LINE, ""]
    for arm in ("n2", "nr2"):
        wood, rock = [rows[m, arm]["score"] / rows[m, "w1"]["score"] - 1 for m in ("acg_woodfloor051", "acg_rock035")]
        score = rows["acg_woodfloor051", arm]["score"]
        word = "NO" if rock > CONTROL else "WORKS" if score < LINE else "HELPS" if wood <= -HELPS else "NO"
        out.append("- %s: WoodFloor051 %.5f (%+.1f%%), Rock035 %+.1f%%. **%s**" % (arm, score, 100 * wood, 100 * rock, word))
    open(TABLE, "w", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "train":
        train()
    elif what == "table":
        table()
    else:
        raise SystemExit(__doc__)
