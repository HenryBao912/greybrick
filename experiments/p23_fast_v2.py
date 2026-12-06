"""P23: train codec A v2 in less time. The recipe is the frozen v2 of experiments/p20_reserves.py; only the keys below are added.

Development materials only: Tiles101 and Rock035, seed 0. Never the 30 picks or the 14 reserves of textures/bench30.
The time of v2 on the RTX 4080 was about 650 s per material, and the GPU was busy for less than half of it: a step made
about 270 small GPU calls from Python, and the two decoders were chosen with masks that wait for the GPU.

Variants. Kind A = the same training, less overhead (ntc/mip_run.py, train_mips_fast):
  frozen   the frozen v2, no new key. Run again here, so that every time of the table is from the same day.
  a1       "fast": per-level constants computed one time, the two decoders read two slices of the batch, no sync in a step
  a2       a1 + "fast_adam": FastRowAdam for the latents, the fused Adam of PyTorch for the decoders
  a3       a2 + "fast_graph": the whole step is one CUDA graph, replayed (CUDA only)
Kind B (training changes: fewer steps, other precision, other learning rates) would be a v3, not v2. None is in this file yet.

Acceptance for kind A, fixed before the first full run: the bits of the files are the bits of the frozen v2; level 0
within 0.1 dB of the frozen v2 on both materials; each of the levels 0 to 5 within 0.15 dB.
The frozen v2 on these materials: the P19 probes c0039 and c0040 (FROZEN below), batch 65,536, seed 0.
Outcome of the first full runs (c0173 to c0180): that limit of 0.15 dB for the levels 1 to 5 was wrong. The frozen v2,
run again with the same seed, differs from its own record by up to 0.30 dB on the levels 3 to 5.

The seed test, with its rule fixed on 5 Dec 2026 before its runs: frozen and a3, seeds 0, 1, 2, on both materials
(seed 0 = the runs c0173, c0174, c0179, c0180). a3 is "the same result as the frozen v2" if on both materials:
  1. the bits of the files are 19,281,208 in every run;
  2. level 0: |mean of a3 - mean of frozen| is at most 0.10 dB;
  3. levels 1 to 5: |mean of a3 - mean of frozen| is at most the larger of 0.10 dB and the range (largest minus
     smallest) of the three frozen runs at that level.

Usage, from the repo root, with nothing else on the GPU:
  p23_fast_v2.py                    every variant on both materials, in the order of VARIANTS
  p23_fast_v2.py a3 frozen          only these variants
  p23_fast_v2.py report             the table of the seed-0 runs from the records. Runs nothing.
  p23_fast_v2.py seedtest           the seed test from the records: means, ranges and the three checks. Runs nothing.
Env: SEEDS (default "0"). The seed is the outer loop.
Names p23_<material>_<variant> for seed 0, p23_<material>_<variant>_seed<N> for the other seeds. Files in out/<name>/, scored from the files, as the frozen v2 is.
Records go to the file that NTC_RUNS names (on the PC: NTC_RUNS=results/runs_pc.jsonl NTC_RUN_PREFIX=c).
"seconds" of a record is from the making of the model to the end of the writing of the files, as in the P20 records.
The GPU load is the median of nvidia-smi's utilization, read every 2 seconds during the run; it is printed, not recorded.
Resumable: a run whose name has its record is not made again.
"""
import json
import os
import statistics
import subprocess
import sys
import threading
import time

from p17_bench30 import environment, keep_awake, step
from p20_reserves import RUN_FILES, names_done, v2_config

sys.path.insert(0, ".")
from ntc.mip_run import run_mip  # noqa: E402
from ntc.run import RUNS  # noqa: E402

MATERIALS = ("Tiles101", "Rock035")
VARIANTS = {
    "frozen": {},
    "a1": {"fast": True},
    "a2": {"fast": True, "fast_adam": True},
    "a3": {"fast": True, "fast_adam": True, "fast_graph": True},
}
FROZEN = {"Tiles101": "p19_tiles101_mix62_h64-48-32_b64k_far2_hd0.6-0.15",
          "Rock035": "p19_rock035_mix62_h64-48-32_b64k_far2_hd0.6-0.15"}
LEVEL0_LIMIT, LEVELS_LIMIT = 0.1, 0.15
V2_BITS = 19281208                                                 # the files of the frozen v2 at 2048 x 2048
SEED_TEST = {"variants": ("frozen", "a3"), "seeds": (0, 1, 2), "level0": 0.10, "levels": 0.10}


def run_name(material, variant, seed=0):
    return "p23_%s_%s%s" % (material.lower(), variant, "_seed%d" % seed if seed else "")


def records():
    found = {}
    for path in sorted(set(RUN_FILES + [RUNS])):
        if os.path.exists(path):
            for line in open(path):
                if line.strip():
                    rec = json.loads(line)
                    found[rec["name"]] = rec
    return found


class GpuLoad:
    """The utilization that nvidia-smi reports, read every 2 seconds while a run is in progress."""

    def __init__(self):
        self.samples, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self.read, daemon=True)

    def read(self):
        while not self.stop.wait(2.0):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self.samples.append(float(out.split()[0]))
            except Exception:  # noqa: BLE001  no nvidia-smi: no load in the output
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def one_run(material, variant, seed):
    name = run_name(material, variant, seed)
    cfg = {**v2_config("textures/acg_%s/material.json" % material.lower(), name, seed), **VARIANTS[variant], "env": environment()}
    with GpuLoad() as load:
        run_mip(cfg)
    if load.samples:
        print("GPU load of %s: median %.0f%%, mean %.0f%%, %d samples" % (
            name, statistics.median(load.samples), statistics.mean(load.samples), len(load.samples)), flush=True)


def report():
    recs = records()
    print("%-22s %7s %11s  %-41s  %s" % ("run", "seconds", "bits", "PSNR, levels 0 to 5", "minus the frozen v2 (c0039, c0040)"))
    for material in MATERIALS:
        frozen = recs[FROZEN[material]]
        rows = [(FROZEN[material][:22], frozen)] + [(run_name(material, v), recs.get(run_name(material, v))) for v in VARIANTS]
        for name, rec in rows:
            if rec is None:
                print("%-22s no record" % name)
                continue
            psnr = [r["psnr_all"] for r in rec["mips"]]
            diff = [a - b["psnr_all"] for a, b in zip(psnr, frozen["mips"])]
            bits = rec.get("computed_bits", rec["bits"])           # the P19 probes were not written to files
            verdict = ""
            if rec is not frozen and VARIANTS.get(name.rsplit("_", 1)[-1]):
                ok = bits == frozen["bits"] and abs(diff[0]) <= LEVEL0_LIMIT and max(abs(d) for d in diff) <= LEVELS_LIMIT
                verdict = "  within the limits" if ok else "  NOT within the limits"
            print("%-22s %7.0f %11d  %s  %s%s" % (name, rec["seconds"], bits, " ".join("%6.2f" % p for p in psnr),
                                                 " ".join("%+5.2f" % d for d in diff) if rec is not frozen else "", verdict))


def seed_test():
    """The three checks of the seed test (see the top of this file). Returns True if a3 passes on both materials."""
    recs = records()
    names = [run_name(m, v, s) for m in MATERIALS for v in SEED_TEST["variants"] for s in SEED_TEST["seeds"]]
    absent = [n for n in names if n not in recs]
    if absent:
        print("the seed test is not complete. No record: %s" % ", ".join(absent))
        return False
    from_files = all(recs[n].get("measured_from") for n in names)
    bits_ok = from_files and all(recs[n]["bits"] == V2_BITS for n in names)
    print("check 1, bits: %s in all %d runs, scored from the files: %s" % (
        "%d" % V2_BITS if bits_ok else sorted({recs[n]["bits"] for n in names}), len(names), "yes" if bits_ok else "NO"))
    passed = bits_ok
    for material in MATERIALS:
        psnr = {v: [[r["psnr_all"] for r in recs[run_name(material, v, s)]["mips"]] for s in SEED_TEST["seeds"]]
                for v in SEED_TEST["variants"]}
        mean = {v: [statistics.mean(col) for col in zip(*runs)] for v, runs in psnr.items()}
        span = {v: [max(col) - min(col) for col in zip(*runs)] for v, runs in psnr.items()}
        secs = {v: [recs[run_name(material, v, s)]["seconds"] for s in SEED_TEST["seeds"]] for v in SEED_TEST["variants"]}
        print("%s, PSNR of the levels 0 to 5, seeds %s" % (material, ", ".join(str(s) for s in SEED_TEST["seeds"])))
        for v in SEED_TEST["variants"]:
            for s, run in zip(SEED_TEST["seeds"], psnr[v]):
                print("  %-7s seed %d  %s  %5.0f s" % (v, s, " ".join("%6.2f" % p for p in run), recs[run_name(material, v, s)]["seconds"]))
            print("  %-7s mean    %s  %5.0f s" % (v, " ".join("%6.2f" % p for p in mean[v]), statistics.mean(secs[v])))
            print("  %-7s range   %s" % (v, " ".join("%6.2f" % p for p in span[v])))
        diff = [a - f for a, f in zip(mean["a3"], mean["frozen"])]
        limit = [SEED_TEST["level0"]] + [max(SEED_TEST["levels"], r) for r in span["frozen"][1:]]
        ok = [abs(d) <= lim for d, lim in zip(diff, limit)]
        print("  a3 minus frozen  %s" % " ".join("%+6.2f" % d for d in diff))
        print("  limit            %s" % " ".join("%6.2f" % lim for lim in limit))
        print("  check 2, level 0: %s.  check 3, levels 1 to 5: %s" % (
            "yes" if ok[0] else "NO", "yes" if all(ok[1:]) else "NO at level " + ", ".join(str(i) for i in range(1, 6) if not ok[i])))
        passed = passed and all(ok)
    print("a3 %s the seed test." % ("passes" if passed else "does NOT pass"))
    return passed


def main():
    args = sys.argv[1:]
    if args == ["report"]:
        report()
        return
    if args == ["seedtest"]:
        seed_test()
        return
    seeds = [int(x) for x in os.environ.get("SEEDS", "0").split()]
    unknown = [a for a in args if a not in VARIANTS]
    if unknown:
        raise SystemExit("not a variant: %s. Variants: %s" % (", ".join(unknown), ", ".join(VARIANTS)))
    print("device: %s   records: %s" % (environment(), RUNS), flush=True)
    keep_awake()
    failures = []
    for seed in seeds:
        for variant in args or list(VARIANTS):
            for material in MATERIALS:
                name = run_name(material, variant, seed)
                print("=== %s  (%s)" % (name, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
                if name in names_done():
                    print("skip", name, "(it has its record)", flush=True)
                    continue
                step(failures, name, one_run, material, variant, seed)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    if seeds == [0]:
        report()
    else:
        seed_test()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
