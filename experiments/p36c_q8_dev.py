"""P36c: the 8-bit recipe of P36b on the eight development materials.

Why: P36a found one fast decoder for codec A on an RTX 4090 (8-bit integer weights and 8-bit integer values between
the layers, through cooperative vectors: 0.58 ms for a 2048 chain, where the float shader takes 3.95 ms and RTXNTC
0.30 ms). P36b trained v3c for that decoder on one material (Rock035, the Mac, the plain loop): level 0 fell from
32.10 to 31.74 dB (0.37 dB) and level 4 from 46.64 to 44.89 dB (1.76 dB). One material and one seed is not a result.
This is the next step: the same question on the eight development materials, before any clean test.

The two arms, written on 14 Dec 2026 before any run of them:
  v3c    the released recipe, float weights: ntc/presets.py recipe("v3c", cuda=True), as in experiments/p31_v3c.py
  v3c8   v3c with "q8": {"from": 0.5}: the arm `full` of P36b. From half of the steps the two decoders train with the
         8-bit arithmetic of the fast decoder (ntc/q8.py). The second round of P36b tried two changes to it and by
         its rule neither went in, so this is `full` with no change.
Both arms run on one rented RTX 4090 in the fast loop of P23 with TF32 (one test never mixes machines), each on the
eight development materials with the seeds of P29 and P31: seed 0, and seeds 1 and 2 on Tiles101 and Rock035. 24 runs.
The fast loop did not have the 8-bit mode before today (ntc/mip_run.py, train_mips_fast: the switch re-records the
step). tests/test_fast_v2.py checks it against the plain loop on the CPU. The CUDA graph with it runs for the first
time on the pod: `smoke` there, with small runs that are not recorded, before `train`.

THE RULE. For each material: loss = v3c minus v3c8 at level 0 (PSNR over all 8 channels, dB; the mean of three seeds
on Tiles101 and Rock035). Over the eight materials, the median loss and the largest loss.
  The words for the median are those of P36b: at most 0.2 dB = 8-bit arithmetic costs almost nothing; above 0.2 and at
  most 0.6 dB = a small cost; above 0.6 dB = a large cost.
  v3c8 is READY for a clean test against RTXNTC, with no further change, if all of these hold:
    a. the median loss is at most 0.6 dB;
    b. no material loses more than 1.25 dB. That is v3c's median margin over RTXNTC at level 0 in the third clean
       test: a material that loses more has lost a whole typical margin;
    c. every run is scored from its files, and every v3c8 file is at most 4.70 bpp;
    d. the shader check below passes for every v3c8 file.
  If a. or b. fails, v3c8 is NOT changed and run again to make the line hold. The 8-bit decoder then needs more work
  first, and that work is a new experiment with its own rule.
Reported with no limit: the loss at levels 1 to 5 (median and largest), the stored size, the time of a run in each arm,
v3c of this pod minus the records of P31 from the PC (p31_<key>_v3c: another machine, so not a part of the rule), and
Rock035 seed 0 next to the Mac's 0.37 dB.

THE CHECK (d). The v3c8 files are copied to the Mac. Each one is decoded there by the shader of P36a in mode 2 (packed
8-bit dot products, through MoltenVK) with the integers of the file, as in P36b. The shader output must be at least
50 dB from the PyTorch decode over the whole chain. And level 0 of the PyTorch decode on the Mac must be within
0.01 dB of the record that the pod wrote: the file is the same decoder on both machines. Mode 3 (cooperative vectors)
uses the same integers; it is not run here.

WHAT I EXPECT (guesses, written before the run). The loss of P36b grew with the quality of the level (0.37 dB at
32 dB, 1.76 dB at 47 dB), so I expect the same across materials. Rock035, Bark012, Ground054: 0.25 to 0.5 dB.
Hutong, the stand-in bricks, Fabric061 (35 dB): 0.3 to 0.8 dB. Tiles101 (43 dB): 0.8 to 2.5 dB. WoodFloor051 (47 dB):
1.5 to 4 dB. So: median 0.4 to 0.7 dB, and line b. fails on WoodFloor051 and perhaps on Tiles101. I am not sure of
this: the noise of the 8-bit values may be smaller on a smooth material. Rock035 on the pod: 0.25 to 0.5 dB, as on
the Mac. A v3c8 run takes 1.1 to 1.4 times the time of a v3c run.

What this is not: a test against RTXNTC, and not a clean test. The development materials are the ones the recipe was
chosen on.

Usage, from the repo root:
  p36c_q8_dev.py smoke     pod: both arms, 256x256, 4,000 steps, in the fast loop; records go to a scratch file
  p36c_q8_dev.py train     pod: the 24 runs (a run with its record is skipped). NTC_RUNS=results/runs_pod.jsonl
                           NTC_RUN_PREFIX=p. Order: seed 0 of every material first, v3c then v3c8.
  p36c_q8_dev.py check     Mac: the shader check of every v3c8 file in out/; lines go to results/logs/p36c_check.jsonl
  p36c_q8_dev.py report    the table and the lines of the rule, from the records and the check log
  p36c_q8_dev.py plan      which runs have their record
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

# key of the run names -> folder in textures/ (DEV of experiments/p29_v3.py, written out: this file imports no torch
# for `report`)
DEV = {"tiles101": "acg_tiles101", "rock035": "acg_rock035", "hutong2k": "hutong_wall", "ground054": "acg_ground054",
       "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "bark012": "acg_bark012", "standin2k": "standin_bricks"}
THREE_SEEDS = ("tiles101", "rock035")
ARMS = {"v3c": {}, "v3c8": {"q8": {"from": 0.5}}}
LIMITS = {"median": 0.6, "largest": 1.25, "bpp": 4.70, "shader_db": 50.0, "level0_same": 0.01}
POD_RUNS = "results/runs_pod.jsonl"
CHECK_LOG = "results/logs/p36c_check.jsonl"
MAC_LOSS = 0.37                                            # P36b: r2376 minus r2541, Rock035 seed 0, level 0


def seed_part(seed):
    return "_seed%d" % seed if seed else ""


def seeds_of(key):
    return (0, 1, 2) if key in THREE_SEEDS else (0,)


def name_of(key, arm, seed=0):
    return "p36c_%s_%s%s" % (key, arm, seed_part(seed))


def manifest_of(key):
    return "textures/%s/material.json" % DEV[key]


def runs():
    """(name, key, arm, seed): seed 0 of every material first, so that a complete one-seed set comes first."""
    return [(name_of(key, arm, seed), key, arm, seed)
            for seed in (0, 1, 2) for key in DEV if seed in seeds_of(key) for arm in ARMS]


def records():
    out = {}
    for path in sorted({POD_RUNS, "results/runs_pc.jsonl", os.environ.get("NTC_RUNS", POD_RUNS)}):
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    out[r["name"]] = r
    return out


def config(name, key, arm, seed):
    from ntc import presets
    return {**presets.recipe("v3c", cuda=True), **ARMS[arm], "name": name, "material": manifest_of(key), "size": None,
            "seed": seed, "save_folder": "out/" + name}


def environment():
    import torch
    return {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def smoke():
    """Small runs of both arms through the same code path as `train`. Not a result: 256x256 and 4,000 steps."""
    from ntc import run as ntc_run
    from ntc.mip_run import run_mip
    assert "smoke" in ntc_run.RUNS, "set NTC_RUNS to a scratch file with 'smoke' in its name"
    out = {}
    for arm in ARMS:
        name = "p36c_smoke_%s" % arm
        cfg = {**config(name, "rock035", arm, 0), "size": 256, "steps": 4000, "env": environment()}
        out[arm] = run_mip(cfg)
    f, q = out["v3c"], out["v3c8"]
    print("smoke: v3c %.2f dB in %.0f s, v3c8 %.2f dB in %.0f s; v3c8 has cuts %s and %.3f bpp against %.3f" % (
        f["psnr_all"], f["seconds"], q["psnr_all"], q["seconds"], q["config"]["q8"]["hmax"], q["bpp"], f["bpp"]))
    ok = q["config"]["q8"].get("hmax") is not None and q["psnr_all"] > f["psnr_all"] - 3.0 and "container_bits" in q
    print("P36C_SMOKE %s" % ("ok" if ok else "NOT OK"))
    if not ok:
        raise SystemExit(1)


def train():
    from ntc.mip_run import run_mip
    env, failures, rows = environment(), [], runs()
    for n, (name, key, arm, seed) in enumerate(rows):
        if name in records():
            print("skip %s (it has its record)" % name, flush=True)
            continue
        print("=== run %d of %d: %s  (%s)" % (n + 1, len(rows), name, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        try:
            run_mip({**config(name, key, arm, seed), "env": env})
        except Exception:  # noqa: BLE001  a failure is printed and listed, and the next run starts
            import traceback
            traceback.print_exc()
            failures.append(name)
            print("FAILED: %s" % name, flush=True)
    print("=== end (%s). Failed runs: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    if failures:
        raise SystemExit(1)


def check():
    import p36b_q8_train as p36b
    recs, done = records(), set()
    if os.path.exists(CHECK_LOG):
        done = {json.loads(line)["name"] for line in open(CHECK_LOG) if line.strip()}
    for key in DEV:
        original = None
        for seed in seeds_of(key):
            name = name_of(key, "v3c8", seed)
            folder = "out/" + name
            if name in done:
                print("skip %s: it has its line in %s" % (name, CHECK_LOG))
                continue
            if not os.path.exists(os.path.join(folder, "header.json")) or name not in recs:
                print("no file or no record for %s" % name)
                continue
            if original is None:
                original = p36b.level0_of(manifest_of(key), None)
            size = recs[name]["resolution"]
            rec = p36b.check_file(name, name, folder, "out/p36c_data/" + name, "out/p36c_spv/" + name, original, size, CHECK_LOG)
            print("       level 0 in the record of the pod: %.3f dB (the Mac's PyTorch decode differs by %+.4f dB)" % (
                recs[name]["mips"][0]["psnr_all"], rec["level0_psnr_pytorch"] - recs[name]["mips"][0]["psnr_all"]), flush=True)


def levels(r):
    return [m["psnr_all"] for m in r["mips"]][:6]


def mean_levels(rs):
    return [sum(levels(r)[k] for r in rs) / len(rs) for k in range(6)]


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


def report():
    recs = records()
    checks = {}
    if os.path.exists(CHECK_LOG):
        for line in open(CHECK_LOG):
            if line.strip():
                c = json.loads(line)
                checks[c["name"]] = c
    rows, missing, files_ok, check_ok, check_missing = [], [], True, True, []
    for key in DEV:
        names = {arm: [name_of(key, arm, s) for s in seeds_of(key)] for arm in ARMS}
        gone = [n for arm in ARMS for n in names[arm] if n not in recs]
        if gone:
            missing += gone
            continue
        f, q = [recs[n] for n in names["v3c"]], [recs[n] for n in names["v3c8"]]
        for r in f:
            files_ok &= "measured_from" in r and 0 <= r["bits"] - r["computed_bits"] < 8
        for r in q:
            files_ok &= "measured_from" in r and "container_bits" in r and r["bpp"] <= LIMITS["bpp"]
            c = checks.get(r["name"])
            if c is None:
                check_missing.append(r["name"])
            else:
                check_ok &= c["psnr_shader_to_pytorch"] >= LIMITS["shader_db"] and abs(c["level0_psnr_pytorch"] - levels(r)[0]) <= LIMITS["level0_same"]
        a, b = mean_levels(f), mean_levels(q)
        pc = [recs[n] for n in ("p31_%s_v3c%s" % (key, seed_part(s)) for s in seeds_of(key)) if n in recs]
        rows.append({"key": key, "float": a, "q8": b, "loss": [x - y for x, y in zip(a, b)], "bpp": (f[0]["bpp"], q[0]["bpp"]),
                     "seconds": (sum(r["seconds"] for r in f) / len(f), sum(r["seconds"] for r in q) / len(q)),
                     "pc": a[0] - mean_levels(pc)[0] if len(pc) == len(f) else None,
                     "seed0": levels(f[0])[0] - levels(q[0])[0]})
    print("v3c (float) and v3c8 (8-bit decoders) on the development materials, levels 0 to 5, dB; the third line is the loss")
    for r in rows:
        print("  %-13s %s  %.3f bpp  %4.0f s" % (r["key"], "  ".join("%5.2f" % x for x in r["float"]), r["bpp"][0], r["seconds"][0]))
        print("  %-13s %s  %.3f bpp  %4.0f s" % ("", "  ".join("%5.2f" % x for x in r["q8"]), r["bpp"][1], r["seconds"][1]))
        print("  %-13s %s%s" % ("", "  ".join("%+5.2f" % -x for x in r["loss"]),
                                "" if r["pc"] is None else "  v3c here minus the PC's record at level 0: %+.2f" % r["pc"]))
    if missing:
        print("runs with no record yet: %s" % ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
        return
    loss0 = [r["loss"][0] for r in rows]
    med, most = median(loss0), max(loss0)
    worst = rows[loss0.index(most)]["key"]
    word = "8-bit arithmetic costs almost nothing" if med <= 0.2 else "a small cost" if med <= LIMITS["median"] else "a large cost"
    yes = lambda ok: "yes" if ok else "NO"  # noqa: E731
    print("\nlevel 0, loss over the eight materials: median %.2f dB (%s), largest %.2f dB (%s)" % (med, word, most, worst))
    print("a. the median loss is at most %.1f dB: %s" % (LIMITS["median"], yes(med <= LIMITS["median"])))
    print("b. no material loses more than %.2f dB: %s" % (LIMITS["largest"], yes(most <= LIMITS["largest"])))
    print("c. every run scored from its files, every v3c8 file at most %.2f bpp: %s" % (LIMITS["bpp"], yes(files_ok)))
    if check_missing:
        print("d. the shader check: NOT COMPLETE, no line for %d file(s)" % len(check_missing))
    else:
        print("d. the shader check, every v3c8 file at least %.0f dB from PyTorch and level 0 within %.2f dB of the pod's record: %s" % (
            LIMITS["shader_db"], LIMITS["level0_same"], yes(check_ok)))
    ready = med <= LIMITS["median"] and most <= LIMITS["largest"] and files_ok and check_ok and not check_missing
    print("verdict: v3c8 is %s" % ("READY for a clean test against RTXNTC" if ready else "NOT ready for a clean test against RTXNTC"))
    print("reported with no limit:")
    print("  loss at levels 1 to 5, median:  %s" % "  ".join("%.2f" % median([r["loss"][k] for r in rows]) for k in range(1, 6)))
    print("  loss at levels 1 to 5, largest: %s" % "  ".join("%.2f" % max(r["loss"][k] for r in rows) for k in range(1, 6)))
    print("  time of a run, mean: v3c %.0f s, v3c8 %.0f s (%.2f times)" % (
        sum(r["seconds"][0] for r in rows) / len(rows), sum(r["seconds"][1] for r in rows) / len(rows),
        sum(r["seconds"][1] for r in rows) / sum(r["seconds"][0] for r in rows)))
    rock = [r for r in rows if r["key"] == "rock035"][0]
    print("  Rock035 seed 0: loss %.2f dB here (fast loop, RTX 4090), %.2f dB on the Mac (plain loop, P36b)" % (rock["seed0"], MAC_LOSS))
    if all(r["pc"] is not None for r in rows):
        print("  v3c here minus the PC's records at level 0: median %+.2f dB, from %+.2f to %+.2f" % (
            median([r["pc"] for r in rows]), min(r["pc"] for r in rows), max(r["pc"] for r in rows)))


def plan():
    recs = records()
    rows = runs()
    print("%d of %d runs have their record" % (sum(r[0] in recs for r in rows), len(rows)))
    for name, _, _, _ in rows:
        if name not in recs:
            print("  not yet: %s" % name)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"smoke": smoke, "train": train, "check": check, "report": report, "plan": plan}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
