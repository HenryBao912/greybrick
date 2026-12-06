"""P24: smaller decoders for codec A v2: how much quality does a cheaper decode cost? A screening, not a test.

Development materials only: Tiles101 and Rock035. Never the 30 picks or the 14 reserves of textures/bench30.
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

Usage, from the repo root, with nothing else on the GPU:
  p24_small_decoders.py                     round 1 on both materials
  p24_small_decoders.py n32-32_f32-32 ...   only these variants: n<near>_f<far>, layers joined by "-"
  p24_small_decoders.py report              the table from the records. Runs nothing.
Env: SEEDS (default "0"). The seed is the outer loop.
Names p24_<material>_n<near>_f<far> for seed 0, with _seed<N> for the other seeds. Files in out/<name>/, scored from the files.
Records go to the file that NTC_RUNS names (on the PC: NTC_RUNS=results/runs_pc.jsonl NTC_RUN_PREFIX=c).
Resumable: a run whose name has its record is not made again.
There is no pass or fail: the report is a curve. The seed spread of level 0 is about 0.1 to 0.2 dB (P23), so a smaller
difference between two variants means nothing.
"""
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
    run_mip({**v2_config("textures/acg_%s/material.json" % material.lower(), name, seed), "hidden": near, "hidden_far": far,
             **FAST, "env": environment()})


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
    variants = args or ROUND_1
    for variant in variants:
        try:
            sizes(variant)
        except (ValueError, IndexError):
            raise SystemExit("not a variant: %s. Write n<near>_f<far>, for example n32-32_f64-48-32" % variant)
    seeds = [int(x) for x in os.environ.get("SEEDS", "0").split()]
    print("device: %s   records: %s   seeds: %s" % (environment(), RUNS, seeds), flush=True)
    keep_awake()
    failures = []
    for seed in seeds:
        for variant in variants:
            for material in MATERIALS:
                name = run_name(material, variant, seed)
                print("=== %s  (%s)" % (name, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
                if name in names_done():
                    print("skip", name, "(it has its record)", flush=True)
                    continue
                step(failures, name, one_run, material, variant, seed)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    report()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
