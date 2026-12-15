"""P38: v3c and v3sc in the Metal decoder on the iPhone (the phone app's chain stage), checked against PyTorch and timed.

Why: v3c is the main recipe, and the direction of 15 Dec is codec A on Apple devices, with its decoder at run time
(P37 closed the path with no decoder). The decode time of v3c and v3sc is measured on the laptop only (P34). On the
phone the repo has v2, v3 and v3s (P30). The README says so in two places: "They are not timed on the phone."
This test fills that gap. It cannot open or close the Apple direction: it has no rival and no line for one. It says
if the claims of P34 ("v3c costs what v2 costs", "v3sc costs what v3s costs at levels 0 and 1") hold on a phone GPU.

The files: the hutong wall (a development material, the material of the phone app's ASTC files), seed 0, all trained on
this Mac with the frozen loop: v2 out/p22_hutong2k_v2, v3s out/p30_hutong2k_v3s, v3c out/p34_hutong2k_v3c (r2378),
v3sc out/p34_hutong2k_v3sc (trained on 15 Dec 2026 for this test, with the command of P34; its quality is not a
result here).

The run: the app needs no new code. Its chain stage reads the list of recipes from Data/chain/meta.json and times them
in that order: full0, wall and wall12 for each (the scenes of scripts/v2_shader_bench.py without `plane`), 30 frames,
half precision, in both states (alone and loaded, phone/README.md). The list of this test, for ONE press of "v2 decode":
    warm, v2, v3c, v3sc, v3s, v3s, v3sc, v3c, v2        (labels warm, v2_a, v3c_a, v3sc_a, v3s_a, v3s_b, ... v2_b)
  warm   the v2 file one more time, at the start. It is recorded and reported, and it is in no figure of the rule.
         Reason: in the phone records of P30 the recipe in the first place was fast and the one in the last place slow.
         The same v2 file took 43.4 ms first and 53.0 ms last (full0), v3s 25.0 ms first and 31.5 ms last, with the
         thermal state "nominal" in every record; v3 in the middle place took 49.90 and 49.89 ms.
  order  the four recipes one time in one order and one time in the reverse order, as P30 and P34. The two recipes
         of each comparison (v2 with v3c, v3sc with v3s) are neighbors in both halves.
The phone: Low Power Mode off, other apps closed, cable disconnected, the phone cool, the app in front.

THE RULE, written on 15 Dec 2026 before the data of the test is on the phone and before any record.
  The figure of a recipe in a scene: the mean of its two records (order a and order b), the median frame time of the
  alone state in half precision (`gpu_ms_per_frame`), as the phone rows of P30 in the README.
  "Equal" = within 5%. P22 and P34 used 3% on the laptop. The phone gets 5% because its records move more: see `warm`.
    line 1   v3c is equal to v2 in each of the three scenes.
    line 2   v3sc is equal to v3s in full0 and in wall (the same decoder 48,32,24 at levels 0 and 1).
    line 3   v3sc is below v2 by more than 5% in each of the three scenes.
  Each line HOLDS or DOES NOT HOLD. There is no word for the whole test.
  A run is not valid if a record has the thermal state "serious" or "critical", or Low Power Mode on. Then the run is
  made one more time with a cool phone, and both runs are kept and reported. A valid run is not made again.
  Also reported, whatever they show: each order by itself, the loaded state, the least frame time, the `warm` records,
  the thermal states, and ASTC in hardware.

THE CHECK. Every record: at least 99.99% of the checked values within 1 step of the PyTorch decode, and the largest
difference at most 2 (the phone records of P30 have 1, and 2 for v2 in wall). The phone compares every 8th row.
Before the phone: `mac` runs the same data and the same list through the same Swift code on the laptop (5 frames, no
record, no time is used) and must pass this check.

WHAT I EXPECT (guesses, written before the run).
  v2 after the warm-up: 48 to 54 ms in full0, 225 to 260 ms in wall, 235 to 265 ms in wall12.
  line 1 holds: v3c / v2 is 0.97 to 1.03 in all three scenes.
  line 2 holds: v3sc / v3s is 0.97 to 1.03 in full0 and wall. v3sc in full0: 27 to 32 ms.
  line 3 holds: v3sc / v2 is 0.55 to 0.65 in full0 and wall, and 0.85 to 0.95 in wall12 (the laptop: 0.60, 0.62, 0.89).
  v3s in wall12 is above v2 (its far decoder is 96,64,32), by 1.2 to 1.35 times.
  Order b is slower than order a for the same recipe, by 0 to 8%.
  The thermal state reaches "fair" and not "serious". The whole run takes 6 to 8 minutes.
  The check passes for every record.
If a line does not hold, it is reported as it is. No file is trained again and no setting changes to make it hold.

Added on 15 Dec 2026 after the run (records r2545 to r2572, one valid run; its table is
results/logs/p38_table_run1.log). Git does NOT prove that the rule came first. The phone run started before the
commit of this file: the first record has the time 19:31:02 and the last 19:37:10, and the commit 3a1108f has
19:35:07. The text above was written before the run and was not changed after 18:46:47 (the time of the file on
disk; the app with the list was built at 19:08); the commit holds that text. The
session that wrote the rule and the table code read no record before the commit, and the code below did not change.
The records do not say if the cable was disconnected.
The three lines hold. Guesses: right for the times of v2, for the three lines and their ranges but one, for v3sc in
full0, for v3s in wall12 and for the check. Wrong: v3sc / v2 in wall12 is 0.842 (the guess was 0.85 to 0.95); order
b is 8.1 to 9.8% slower than order a for v2 (the guess was 0 to 8%; v3c 2.2 to 5.4%, v3sc and v3s 0.7 to 2.2%); the
thermal state was "nominal" in every record (the guess was "fair"). The run took a little more than 6 minutes.

Usage, from the repo root (Mac):
  p38_phone_v3c.py data        the shader data of v3c and v3sc (P34's export), then Data/chain of the phone app with the list
  p38_phone_v3c.py mac         the check on the laptop: builds out/phone_bench, runs the chain stage with 5 frames
  p38_phone_v3c.py add FILE    FILE = the JSON lines the app shared. The chain records go into results/runs.jsonl with
                               the names p38_phone_chain_<label>_<scene>_half and the field p38_run (1, 2, ...)
  p38_phone_v3c.py table       the figures and the lines of the rule (env RUN: which run; default the last)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

DATA = {"v2": "out/p30_data_hutong2k/v2", "v3c": "out/p34_data_hutong2k/v3c", "v3sc": "out/p34_data_hutong2k/v3sc",
        "v3s": "out/p30_data_hutong2k/v3s"}
ORDER = ("v2", "v3c", "v3sc", "v3s")
LIST = [("warm", "v2")] + [(r + "_a", r) for r in ORDER] + [(r + "_b", r) for r in ORDER[::-1]]
SCENES = ("full0", "wall", "wall12")
CHAIN = "phone/GreybrickBench.swiftpm/Data/chain"
RUNS = os.environ.get("NTC_RUNS", "results/runs.jsonl")
LIMITS = {"equal": 0.05, "within1": 0.9999, "largest": 2, "bad_thermal": ("serious", "critical")}
LINES = (("line 1", "v3c", "v2", SCENES, "equal"), ("line 2", "v3sc", "v3s", ("full0", "wall"), "equal"),
         ("line 3", "v3sc", "v2", SCENES, "below"))


def data():
    subprocess.run([sys.executable, os.path.join(HERE, "p34_v3c_shader.py"), "export"], check=True, env={**os.environ, "KEY": "hutong2k"})
    from v2_shader_bench import phone
    phone(["%s=%s" % (r, DATA[r]) for r in ORDER], out=CHAIN)
    path = os.path.join(CHAIN, "meta.json")
    meta = json.load(open(path))
    meta["recipes"] = [{"label": label, "folder": folder} for label, folder in LIST]
    json.dump(meta, open(path, "w"), indent=1)
    print("the list of %s: %s" % (path, ", ".join(label for label, _ in LIST)))


def check(rec):
    """The check of one record. ASTC records have no PyTorch decode."""
    if "share_within_1_of_torch" not in rec:
        return True
    return rec["share_within_1_of_torch"] >= LIMITS["within1"] and rec["max_diff_to_torch"] <= LIMITS["largest"]


def mac():
    core = sorted(os.path.join("phone/GreybrickBench.swiftpm/Core", f) for f in os.listdir("phone/GreybrickBench.swiftpm/Core"))
    subprocess.run(["swiftc", "-O", *core, "phone/mac/main.swift", "-o", "out/phone_bench"], check=True)
    out = subprocess.run(["out/phone_bench", os.path.dirname(CHAIN), "chain", "5"], check=True, capture_output=True, text=True).stdout
    recs = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    for r in recs:
        print("%-34s %8.3f ms  within 1 step %s  largest %s  %s" % (
            r["name"], r["gpu_ms_per_frame"], "%.4f%%" % (100 * r["share_within_1_of_torch"]) if "share_within_1_of_torch" in r else "-",
            r.get("max_diff_to_torch", "-"), "ok" if check(r) else "FAILS THE CHECK"))
    want = ["phone_chain_%s_%s_half" % (label, s) for label, _ in LIST for s in SCENES]
    have = [r["name"] for r in recs if r.get("method") == "ours"]
    assert have == want, "the records are not the list: %s" % have
    assert all(check(r) for r in recs), "a record fails the check"
    print("the laptop check passed: %d records in the order of the list (5 frames; no time here is a result)" % len(have))


def all_records():
    if not os.path.exists(RUNS):
        return []
    return [r for r in (json.loads(x) for x in open(RUNS)) if r.get("name", "").startswith("p38_phone_chain_")]


def records():
    recs = all_records()
    if not recs:
        return [], 0
    run = int(os.environ.get("RUN") or max(r["p38_run"] for r in recs))
    return [r for r in recs if r["p38_run"] == run], run


def add(path):
    from ntc.run import log_run
    run = max([r["p38_run"] for r in all_records()] + [0]) + 1
    lines = [json.loads(x) for x in open(path) if x.strip()]
    chain = [r for r in lines if r.get("name", "").startswith("phone_chain_")]
    print("%s: %d lines, %d of the chain stage; they become run %d" % (path, len(lines), len(chain), run))
    for r in chain:
        rec = {**r, "name": "p38_" + r["name"], "p38_run": run}     # the line keeps the time the phone wrote
        print(log_run(rec), rec["name"])


def table():
    recs, run = records()
    if not recs:
        raise SystemExit("no record of P38 in %s" % RUNS)
    by = {(r.get("recipe"), r.get("scene")): r for r in recs}
    print("P38, run %d: %d records, %s to %s. %s, %s" % (run, len(recs), recs[0]["run_id"], recs[-1]["run_id"], recs[0].get("machine"), recs[0].get("os")))
    bad = [r["name"] for r in recs if r.get("thermal_before") in LIMITS["bad_thermal"] or r.get("thermal_after") in LIMITS["bad_thermal"]
           or r.get("low_power_mode")]
    print("valid run: %s" % ("yes" if not bad else "NO (%s)" % ", ".join(bad)))
    fails = [r["name"] for r in recs if not check(r)]
    print("the check: %s" % ("passed for every record" if not fails else "FAILS for %s" % ", ".join(fails)))
    print("thermal states in the order of the records: %s" % " ".join("%s>%s" % (str(r.get("thermal_before"))[:4], str(r.get("thermal_after"))[:4]) for r in recs))
    fig = {}
    for key, title in (("gpu_ms_per_frame", "alone, median (the figure of the rule)"), ("gpu_ms_per_frame_loaded", "loaded, median"),
                       ("gpu_ms_min", "alone, least frame")):
        print("\n%s, ms" % title)
        print("%-6s %-7s %9s %9s %9s %8s" % ("recipe", "scene", "order a", "order b", "mean", "/ v2"))
        for scene in SCENES:
            for recipe in ORDER:
                a, b = by.get((recipe + "_a", scene)), by.get((recipe + "_b", scene))
                if a is None or b is None:
                    print("%-6s %-7s  no record" % (recipe, scene))
                    continue
                mean = (a[key] + b[key]) / 2
                fig[key, recipe, scene] = mean
                base = fig.get((key, "v2", scene))
                print("%-6s %-7s %9.2f %9.2f %9.2f %8s" % (recipe, scene, a[key], b[key], mean, "%.3f" % (mean / base) if base else "-"))
        if key == "gpu_ms_per_frame":
            print("warm   " + "  ".join("%s %.2f" % (s, by["warm", s][key]) for s in SCENES if ("warm", s) in by))
    for r in recs:
        if r.get("method") != "ours":
            print("\n%s: alone %.3f ms, loaded %.3f ms" % (r["name"], r["gpu_ms_per_frame"], r.get("gpu_ms_per_frame_loaded", float("nan"))))
    print("\nTHE RULE (alone, median, the mean of the two orders; equal = within %d%%)" % (100 * LIMITS["equal"]))
    for name, x, y, scenes, kind in LINES:
        ratios = [fig["gpu_ms_per_frame", x, s] / fig["gpu_ms_per_frame", y, s] for s in scenes]
        holds = all(abs(q - 1) <= LIMITS["equal"] for q in ratios) if kind == "equal" else all(q < 1 - LIMITS["equal"] for q in ratios)
        print("%s  %s %s %s: %s  ->  %s" % (name, x, "equal to" if kind == "equal" else "below", y,
                                           ", ".join("%s %.3f" % (s, q) for s, q in zip(scenes, ratios)), "HOLDS" if holds else "DOES NOT HOLD"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "data":
        data()
    elif what == "mac":
        mac()
    elif what == "add":
        add(sys.argv[2])
    elif what == "table":
        table()
    else:
        raise SystemExit(__doc__)
