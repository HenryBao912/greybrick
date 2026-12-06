"""P24: smaller decoders for codec A v2: how much quality does a cheaper decode cost? A screening, not a test.

Development materials only. Rounds 1 to 3: Tiles101 and Rock035. Round 4: the six other development materials.
Never the 30 picks or the 14 reserves of textures/bench30.
These variants are candidates for a new recipe. They are not v2.

Why: the decode time follows the multiplies of the decoder almost directly, and v2 has 7,424 per texel on levels 0 and 1.
Everything is the v2 recipe of experiments/p20_reserves.py but the hidden layers of the two decoders:
  "hidden"      the decoder of levels 0 and 1 (the "near" decoder): most of the texels that a frame reads
  "hidden_far"  the decoder of levels 2 and smaller (ntc/mip_layers.py, new in P24). v2: the same as "hidden".
Multiplies per texel of a decoder = 40 * h1 + h1 * h2 + ... + h_last * 8 (40 inputs: 28 latent values and 12 of the position).
The runs use the fast loop of P23 (fast, fast_adam, fast_graph), which P23 accepted as the same result as the frozen loop.
The baseline is v2 with that loop: the three seeds of p23_<material>_a3. It is not run again here.

Round 1: the far decoder stays 64,48,32, the near decoder takes the sizes of ROUND_1. Seed 0.
Round 2, fixed on 5 Dec 2026 after the report of round 1 (the first cut, 7,424 to 4,416 multiplies, costs most of the
quality, and three layers beat two at the same cost):
  B, run first, seed 0, far decoder 64,48,32: two sizes between v2 and 4,864 multiplies and two shapes of four layers
       p24_small_decoders.py n64-32-24_f64-48-32 n48-48-32_f64-48-32 n32-32-24-16_f64-48-32 n32-24-24-16_f64-48-32
  A, seeds 0, 1, 2: three near sizes of round 1, with the far decoder at the same size and with the far decoder 64,48,32
       SEEDS="0 1 2" p24_small_decoders.py n48-32-24_f48-32-24 n32-32-16_f32-32-16 n32-24-16_f32-24-16                                            n48-32-24_f64-48-32 n32-32-16_f64-48-32 n32-24-16_f64-48-32
Round 3, fixed on 6 Dec 2026 after the report of round 2: seeds 1 and 2 for the two shapes of B that look best
(near 48,48,32 and near 32,32,24,16; far decoder 64,48,32), so that their means are of three seeds as the means of A are
       SEEDS="1 2" p24_small_decoders.py n48-48-32_f64-48-32 n32-32-24-16_f64-48-32
Round 4, fixed on 6 Dec 2026 after the report of round 3. Why: Tiles101 loses 1 dB at the first cut and Rock035 almost
nothing, and it is not known which of the two is typical. The six other development materials (ROUND_4), seed 0, four
runs per material: the v2 baseline with the fast loop (near = far = 64,48,32; no key but the three of the fast loop is
added to the v2 recipe) and the near decoders 48,48,32, 48,32,24 and 32,24,16 with the far decoder 64,48,32. 24 runs.
One seed: a difference at level 0 inside the seed spread (about 0.1 to 0.25 dB) means nothing.
       p24_small_decoders.py round4
The report of round 4 gives level 0 and level 1 per material, and the loss at level 0 of each size on all eight
development materials (Tiles101 and Rock035: the means of three seeds), with its median and range.

Usage, from the repo root, with nothing else on the GPU:
  p24_small_decoders.py                     round 1 on both materials
  p24_small_decoders.py n32-32_f32-32 ...   only these variants: n<near>_f<far>, layers joined by "-"
  p24_small_decoders.py round4              round 4: the six materials of ROUND_4, the four variants of ROUND_4_VARIANTS
  p24_small_decoders.py report              the table of Tiles101 and Rock035 from the records. Runs nothing.
  p24_small_decoders.py report4             the tables of round 4 from the records. Runs nothing.
Env: SEEDS (default "0"). The seed is the outer loop.
Names p24_<material>_n<near>_f<far> for seed 0, with _seed<N> for the other seeds (round 4: the keys of ROUND_4). Files in out/<name>/, scored from the files.
Records go to the file that NTC_RUNS names (on the PC: NTC_RUNS=results/runs_pc.jsonl NTC_RUN_PREFIX=c).
Resumable: a run whose name has its record is not made again.
There is no pass or fail: the report is a curve. The seed spread of level 0 is about 0.1 to 0.2 dB (P23), so a smaller
difference between two variants means nothing.
"""
import json
import os
import re
import statistics
import sys
import time

from p17_bench30 import environment, keep_awake, step
from p20_reserves import V2, names_done, v2_config
from p23_fast_v2 import MATERIALS, VARIANTS, records
from p23_fast_v2 import run_name as p23_name

sys.path.insert(0, ".")
from ntc.mip_run import run_mip  # noqa: E402
from ntc.run import RUNS  # noqa: E402

FAST = VARIANTS["a3"]
ROUND_1 = [[64, 32], [48, 32, 24], [48, 32], [32, 32, 16], [32, 32], [32, 24, 16], [32, 16], [24, 16], [16, 16]]
ROUND_1 = ["n%s_f%s" % ("-".join(str(h) for h in near), "-".join(str(h) for h in V2["hidden"])) for near in ROUND_1]

# Round 4: key (as in MATERIALS of scripts/unity_export.py) -> folder in textures/. With FOLDERS: the eight development materials.
ROUND_4 = {"hutong2k": "hutong_wall", "ground054": "acg_ground054", "woodfloor051": "acg_woodfloor051",
           "fabric061": "acg_fabric061", "bark012": "acg_bark012", "standin2k": "standin_bricks"}
ROUND_4_VARIANTS = ["n64-48-32_f64-48-32", "n48-48-32_f64-48-32", "n48-32-24_f64-48-32", "n32-24-16_f64-48-32"]   # the first is v2
FOLDERS = {"tiles101": "acg_tiles101", "rock035": "acg_rock035", **ROUND_4}


def sizes(variant):
    """'n32-32_f64-48-32' -> ([32, 32], [64, 48, 32])"""
    near, far = variant.split("_")
    if near[0] != "n" or far[0] != "f":
        raise ValueError(variant)
    return [int(h) for h in near[1:].split("-")], [int(h) for h in far[1:].split("-")]


def madds(hidden):
    total, width = 0, 40
    for h in hidden + [8]:
        total, width = total + width * h, h
    return total


def run_name(material, variant, seed=0):
    return "p24_%s_%s%s" % (material.lower(), variant, "_seed%d" % seed if seed else "")


def one_run(material, variant, seed):
    near, far = sizes(variant)
    name = run_name(material, variant, seed)
    other = {} if near == far == V2["hidden"] else {"hidden": near, "hidden_far": far}     # no key: the v2 recipe itself
    run_mip({**v2_config("textures/%s/material.json" % FOLDERS[material.lower()], name, seed), **other, **FAST, "env": environment()})


def references(bpp):
    """Level 0 of RTXNTC (INT8 weights) and of ASTC -exhaustive (the best mix of the five layouts) at a chain bpp, for the eight
    development materials, by the rules of scripts/reserves_report.py: RTXNTC on a straight line between its two nearest rates,
    ASTC's best mix whose mip-0 bpp is at most 0.75 x 1.01 x the chain bpp. Returns {key: (RTXNTC, ASTC)}."""
    sys.path.insert(0, "scripts")
    from astc_layouts_report import mixes_of
    from bench30_report import BEST, against_astc, rate_points
    from rtxntc_report import interp
    lines = lambda path: [json.loads(line) for line in open(path) if line.strip()]  # noqa: E731
    layouts = {(r["material"], r["texture"], r["block"]): r for r in lines("results/astc_layout_runs.jsonl")}
    ntc = [r for r in lines("results/rtxntc_int8_runs.jsonl") if r["training_steps"] == 100000 and "genmips" not in r["name"]]
    out = {}
    for key, folder in FOLDERS.items():
        mixes = mixes_of(layouts, folder)
        mine = [r for r in ntc if r["material"] == folder]
        assert len(mixes) == 540 and len({r["requested_bpp"] for r in mine}) == 6, folder
        points = rate_points(mine, {BEST: mixes}, lambda r: r["int8"]["mips"])
        out[key] = (interp(points, bpp, lambda p: p["level"][0]), against_astc(mixes, bpp, [0.0] * 6, "chain_bpp")[0])
    return out


def report4():
    """Round 4: level 0 and level 1 per material, then the loss at level 0 of each size on the eight development materials."""
    recs = records()
    base_name, cuts = ROUND_4_VARIANTS[0], ROUND_4_VARIANTS[1:]
    level = lambda runs, k: statistics.mean(r["mips"][k]["psnr_all"] for r in runs)  # noqa: E731
    loss, level0 = {v: {} for v in cuts}, {v: {} for v in ROUND_4_VARIANTS}
    print("Round 4, seed 0. PSNR of level 0 and of level 1; minus the v2 baseline of the same material (fast loop, seed 0).")
    print("  %-13s %-21s %5s %10s %6s  %6s %6s  %6s %6s %7s" % ("material", "near _ far", "near", "bits", "bpp", "lev 0", "lev 1", "d 0", "d 1", "seconds"))
    for key in ROUND_4:
        base = recs.get(run_name(key, base_name))
        for variant in ROUND_4_VARIANTS:
            rec = recs.get(run_name(key, variant))
            if rec is None:
                print("  %-13s %-21s no record" % (key, variant))
                continue
            diff = ["%+6.2f" % (rec["mips"][k]["psnr_all"] - base["mips"][k]["psnr_all"]) if base and rec is not base else "" for k in (0, 1)]
            print("  %-13s %-21s %5d %10d %6.3f  %6.2f %6.2f  %6s %6s %7.0f" % (
                key, variant, rec["mlp_madds"], rec["bits"], rec["bpp"], rec["mips"][0]["psnr_all"], rec["mips"][1]["psnr_all"],
                diff[0], diff[1], rec["seconds"]))
            level0[variant][key] = rec["mips"][0]["psnr_all"]
            if base and rec is not base:
                loss[variant][key] = rec["mips"][0]["psnr_all"] - base["mips"][0]["psnr_all"]
    for material in MATERIALS:                                     # Tiles101 and Rock035: the means of the seeds 0, 1, 2
        base = [recs[p23_name(material, "a3", seed)] for seed in (0, 1, 2)]
        level0[base_name][material.lower()] = level(base, 0)
        for variant in cuts:
            runs = [recs[n] for n in (run_name(material, variant, seed) for seed in (0, 1, 2)) if n in recs]
            if len(runs) == 3:
                loss[variant][material.lower()] = level(runs, 0) - level(base, 0)
                level0[variant][material.lower()] = level(runs, 0)
    keys = [m.lower() for m in MATERIALS] + list(ROUND_4)
    print("Level 0 minus v2 on the eight development materials (tiles101, rock035: three seeds; the others: seed 0).")
    print("  %-21s %5s  %s  %7s %7s %7s" % ("near _ far", "near", " ".join("%12s" % k for k in keys), "median", "least", "most"))
    for variant in cuts:
        have = [loss[variant][k] for k in keys if k in loss[variant]]
        print("  %-21s %5d  %s  %s" % (variant, madds(sizes(variant)[0]), " ".join("%+12.2f" % loss[variant][k] if k in loss[variant] else "%12s" % "-" for k in keys),
                                      "%+7.2f %+7.2f %+7.2f" % (statistics.median(have), max(have), min(have)) if have else ""))
    v2_bpp = recs[p23_name(MATERIALS[0], "a3")]["bpp"]
    ref = references(v2_bpp)
    print("Level 0 against the references at v2's chain memory (%.3f bpp; the files of the smaller decoders are up to 0.5%% smaller):" % v2_bpp)
    print("RTXNTC with its INT8 weights, and ASTC -exhaustive, the best mix of the five layouts. Each cell: minus RTXNTC / minus ASTC.")
    print("  %-21s  %s  %s" % ("near _ far", " ".join("%13s" % k for k in keys), "above RTXNTC, level (under 0.2 dB), below"))
    print("  %-21s  %s" % ("RTXNTC / ASTC, dB", " ".join("%6.2f /%5.2f" % ref[k] for k in keys)))
    for variant in ROUND_4_VARIANTS:
        diff = {k: level0[variant][k] - ref[k][0] for k in keys if k in level0[variant]}
        count = (sum(d >= 0.2 for d in diff.values()), sum(abs(d) < 0.2 for d in diff.values()), sum(d <= -0.2 for d in diff.values()))
        print("  %-21s  %s  %d, %d, %d" % (variant, " ".join(
            "%+6.2f /%+5.1f" % (diff[k], level0[variant][k] - ref[k][1]) if k in diff else "%13s" % "-" for k in keys), *count))


def report():
    recs = records()
    variants = {name.split("_", 2)[2].split("_seed")[0] for name in recs if name.startswith("p24_")}
    variants = sorted((v for v in variants if re.fullmatch(r"n[\d-]+_f[\d-]+", v)),   # not c0207, a check run with another name
                      key=lambda v: (-madds(sizes(v)[0]), -madds(sizes(v)[1]), v))
    for material in MATERIALS:
        base = [recs[p23_name(material, "a3", seed)] for seed in (0, 1, 2)]
        mean = [statistics.mean(r["mips"][k]["psnr_all"] for r in base) for k in range(6)]
        print("%s. Multiplies per texel of the near and the far decoder; PSNR of the levels 0 to 5; minus the v2 baseline." % material)
        print("  %-25s %5s %5s %5s %10s %6s  %-41s  %-35s %s" % (
            "near _ far", "seeds", "near", "far", "bits", "bpp", "PSNR", "minus v2 (mean of 3 seeds)", "seconds"))
        print("  %-25s %5d %5d %5d %10d %6.3f  %s  %-35s %5.0f" % (
            "v2: n64-48-32_f64-48-32", 3, base[0]["mlp_madds"], madds(base[0]["config"]["hidden"]), base[0]["bits"], base[0]["bpp"],
            " ".join("%6.2f" % p for p in mean), "", statistics.mean(r["seconds"] for r in base)))
        for variant in variants:
            runs = [recs[n] for n in (run_name(material, variant, seed) for seed in (0, 1, 2)) if n in recs]
            if not runs:
                continue
            psnr = [statistics.mean(r["mips"][k]["psnr_all"] for r in runs) for k in range(6)]
            print("  %-25s %5d %5d %5d %10d %6.3f  %s  %s %5.0f" % (
                variant, len(runs), runs[0]["mlp_madds"], runs[0]["mlp_madds_far"], runs[0]["bits"], runs[0]["bpp"],
                " ".join("%6.2f" % p for p in psnr), " ".join("%+5.2f" % (p - m) for p, m in zip(psnr, mean)),
                statistics.mean(r["seconds"] for r in runs)))


def main():
    args = sys.argv[1:]
    if args == ["report"]:
        report()
        return
    if args == ["report4"]:
        report4()
        return
    round4 = args == ["round4"]
    variants = ROUND_4_VARIANTS if round4 else args or ROUND_1
    for variant in variants:
        try:
            sizes(variant)
        except (ValueError, IndexError):
            raise SystemExit("not a variant: %s. Write n<near>_f<far>, for example n32-32_f64-48-32" % variant)
    seeds = [int(x) for x in os.environ.get("SEEDS", "0").split()]
    print("device: %s   records: %s   seeds: %s" % (environment(), RUNS, seeds), flush=True)
    keep_awake()
    failures = []
    if round4:                                                     # the material is the outer loop, seed 0
        jobs = [(material, variant, 0) for material in ROUND_4 for variant in variants]
    else:
        jobs = [(material, variant, seed) for seed in seeds for variant in variants for material in MATERIALS]
    for material, variant, seed in jobs:
        name = run_name(material, variant, seed)
        print("=== %s  (%s)" % (name, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        if name in names_done():
            print("skip", name, "(it has its record)", flush=True)
            continue
        step(failures, name, one_run, material, variant, seed)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    report4() if round4 else report()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
