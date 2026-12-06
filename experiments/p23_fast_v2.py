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

Usage, from the repo root, with nothing else on the GPU:
  p23_fast_v2.py                    every variant on both materials, in the order of VARIANTS
  p23_fast_v2.py a3 frozen          only these variants
  p23_fast_v2.py report             the table from the records. Runs nothing.
Names p23_<material>_<variant>. Files in out/<name>/, scored from the files, as the frozen v2 is.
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


def run_name(material, variant):
    return "p23_%s_%s" % (material.lower(), variant)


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


def one_run(material, variant):
    name = run_name(material, variant)
    cfg = {**v2_config("textures/acg_%s/material.json" % material.lower(), name, 0), **VARIANTS[variant], "env": environment()}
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


def main():
    args = sys.argv[1:]
    if args == ["report"]:
        report()
        return
    unknown = [a for a in args if a not in VARIANTS]
    if unknown:
        raise SystemExit("not a variant: %s. Variants: %s" % (", ".join(unknown), ", ".join(VARIANTS)))
    print("device: %s   records: %s" % (environment(), RUNS), flush=True)
    keep_awake()
    failures = []
    for variant in args or list(VARIANTS):
        for material in MATERIALS:
            name = run_name(material, variant)
            print("=== %s  (%s)" % (name, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
            if name in names_done():
                print("skip", name, "(it has its record)", flush=True)
                continue
            step(failures, name, one_run, material, variant)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    report()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
