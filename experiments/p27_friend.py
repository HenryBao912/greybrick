"""P27: runs on a third computer (a friend's PC with an NVIDIA GPU), from a fresh clone of the public repository.

How to set the computer up and what to send back: docs/friend-run.md.

    python experiments/p27_friend.py check     is the computer ready? (Python packages, GPU, free disk). Runs nothing.
    python experiments/p27_friend.py           every step that has no record yet, in order. Stop it with Ctrl+C at any
                                               time; started again, it goes on with the first run that has no record.
    python experiments/p27_friend.py plan      which runs have their record
    python experiments/p27_friend.py report    the comparison with the records of the repository

Steps, in this order (`git pull` and start the script again to get the steps of a later version of this file):
  parity      the v2 recipe on Tiles101, seed 0: one time with the fast training loop of P23 and one time with the
              frozen loop. Compared with the same runs of the repository's PC (RTX 4080). It shows whether this GPU
              gives the same result, and how long a compression takes on it.
  reproduce   the frozen v2, seed 0, on five of the 14 reserve materials of the clean test (P20), compared with the
              published records (results/runs_pc.jsonl, p20_<id>_v2 and its two other seeds).
  level4      a screening, seed 0, on the two development materials Tiles101 and Rock035, fast loop. Mip level 4 of v2
              is 2 dB below RTXNTC. Variants (LEVEL4): finer grids for mip levels 4 and smaller (fine_from of
              ntc/mip_layers.py), a larger share of each training step for level 4, a larger decoder for the small levels.
  speed       a screening, seed 0, same materials, fast loop: how short can the training be? Variants (SPEED): fewer
              steps, the same number of texels in fewer and larger steps, higher learning rates, TF32 arithmetic.
  seeds       the level4 and speed variants and the v2 baseline again with seeds 1 and 2.
The two screenings have no pass or fail. Their variants are candidates for a later recipe; the frozen v2 does not
change. `report` prints each variant against the v2 baseline of this computer.

The materials are CC0 packs of ambientcg.com (2K PNG); the script downloads the seven it needs (about 500 MB).
Records go to results/runs_friend.jsonl (ids f0001, ...) and the log to results/logs/p27_friend.log. Both are small
text files with no name, no path of this computer and no account in them: the GPU name and the torch version only.

The rule for "the same result", fixed before the first run on this computer (5 Dec 2026): a run on this computer has
one seed. It counts as reproduced when its level-0 PSNR is within the larger of 0.15 dB and the range of the three
seeds of the repository's PC, of the mean of those three seeds. Levels 1 to 5 are printed with the same limit, for
information. A different GPU gives other rounding, so equal numbers are not expected.
"""
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.setdefault("NTC_RUNS", "results/runs_friend.jsonl")      # before ntc.run is imported
os.environ.setdefault("NTC_RUN_PREFIX", "f")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

LOG = "results/logs/p27_friend.log"
RECORDS = os.environ["NTC_RUNS"]
FAST = {"fast": True, "fast_adam": True, "fast_graph": True}       # the fast loop of P23 (CUDA only), same math
RESERVES = ["Rock043S", "Ground042", "Bricks043", "CorrugatedSteel008C", "Ground079S"]   # the first five of the 14
ASSETS = ["Tiles101", "Rock035"] + RESERVES
LIMIT = 0.15

SCREEN = ["Tiles101", "Rock035"]                                    # the two development materials of the screenings
# The layers of the frozen v2 (V2_LAYERS of experiments/p20_reserves.py), written out so that a variant can change one.
L0 = {"shift": 1, "ch": 6, "bits": 2, "low_bits": 4, "blend": False}
L1 = {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}
HEAD4 = [0.6, 0.15, 0.10, 0.05, 0.07]                               # level 4 gets 7% of a step; in v2 it gets about 3%
LEVEL4 = {
    "g1": {"layers": [{**L0, "fine_from": 2}, L1]},                                   # finer first layer, 4 bits: about +0.07 bpp
    "g2": {"layers": [{**L0, "fine_from": 2, "fine_bits": 2}, L1]},                   # the same at 2 bits: about +0.02 bpp
    "g3": {"layers": [{**L0, "fine_from": 2}, {**L1, "fine_from": 2}]},               # both layers finer: about +0.10 bpp
    "g4": {"layers": [L0, {**L1, "fine_from": 2}]},                                   # only the second layer finer: about +0.02 bpp
    "h1": {"mip_head": HEAD4},                                                        # no change to the file
    "f1": {"hidden_far": [96, 64, 32]},                                               # a larger decoder for levels 2 and smaller
    "g2h1": {"layers": [{**L0, "fine_from": 2, "fine_bits": 2}, L1], "mip_head": HEAD4},
    "g3h1": {"layers": [{**L0, "fine_from": 2}, {**L1, "fine_from": 2}], "mip_head": HEAD4},
}
SPEED = {
    "s48": {"steps": 48000}, "s32": {"steps": 32000}, "s24": {"steps": 24000}, "s16": {"steps": 16000},
    "s48b": {"steps": 48000, "batch": 131072},                                        # the texels of v2 in half the steps
    "s48lr": {"steps": 48000, "lr_grid": 0.09, "lr_mlp": 0.0075},
    "s24lr": {"steps": 24000, "lr_grid": 0.09, "lr_mlp": 0.0075},
    "tf32": {"tf32": True},                                                           # the driver turns TF32 on for this run
    "tf32s48": {"tf32": True, "steps": 48000},
}


def seed_part(seed):
    return "_seed%d" % seed if seed else ""


def specs():
    """Every run, in order: stage, name, asset, seed, fast loop?, changes to the v2 config, and the three runs of the
    repository's PC it is compared with (parity and reproduce only)."""
    out = [{"stage": "parity", "name": "p27_tiles101_v2fast", "asset": "Tiles101", "seed": 0, "fast": True, "cfg": {}, "variant": "v2fast",
            "compare": ["p23_tiles101_a3", "p23_tiles101_a3_seed1", "p23_tiles101_a3_seed2"]},
           {"stage": "parity", "name": "p27_tiles101_v2", "asset": "Tiles101", "seed": 0, "fast": False, "cfg": {}, "variant": "v2",
            "compare": ["p23_tiles101_frozen", "p23_tiles101_frozen_seed1", "p23_tiles101_frozen_seed2"]}]
    out += [{"stage": "reproduce", "name": "p27_%s_v2" % a.lower(), "asset": a, "seed": 0, "fast": False, "cfg": {}, "variant": "v2",
             "compare": ["p20_%s_v2%s" % (a.lower(), s) for s in ("", "_seed1", "_seed2")]} for a in RESERVES]
    for seed in (0, 1, 2):
        for stage, variants in (("level4", LEVEL4), ("speed", SPEED)):
            rows = [("v2fast", {})] + list(variants.items()) if stage == "level4" else list(variants.items())
            for asset in SCREEN:
                for variant, cfg in rows:
                    name = "p27_%s_%s%s" % (asset.lower(), variant, seed_part(seed))
                    if name == "p27_tiles101_v2fast":               # the parity run is this baseline
                        continue
                    out.append({"stage": stage if seed == 0 else "seeds", "name": name, "asset": asset, "seed": seed, "fast": True,
                                "cfg": cfg, "variant": variant, "compare": None, "group": stage})
    return out


STAGES = ["parity", "reproduce", "level4", "speed", "seeds"]


class Tee:
    """Everything that is printed also goes to the log file."""
    def __init__(self, stream, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.stream, self.file = stream, open(path, "a", encoding="utf-8", newline="\n")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()


def lines(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()] if os.path.exists(path) else []


def mine():
    return {r["name"]: r for r in lines(RECORDS)}


def check():
    ok = True
    print("Python %s" % sys.version.split()[0])
    try:
        import numpy
        import PIL
        import torch
        print("torch %s, numpy %s, pillow %s" % (torch.__version__, numpy.__version__, PIL.__version__))
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            print("GPU: %s, %.1f of %.1f GB free" % (torch.cuda.get_device_name(0), free / 2 ** 30, total / 2 ** 30))
            if free < 6 * 2 ** 30:
                print("  less than 6 GB of GPU memory is free: close other programs that use the GPU")
        else:
            ok = False
            print("NOT READY: torch does not see a CUDA GPU. Install the CUDA build of PyTorch (docs/friend-run.md).")
    except ImportError as e:
        ok = False
        print("NOT READY: %s. Install the packages (docs/friend-run.md)." % e)
    free_disk = shutil.disk_usage(ROOT).free / 2 ** 30
    print("free disk: %.0f GB (the run needs about 2 GB)" % free_disk)
    ok = ok and free_disk > 3
    print("ready" if ok else "not ready")
    return ok


def fetch():
    from fetch_assets import fetch_one
    for asset in ASSETS:
        dest = os.path.join("textures", "acg_" + asset.lower())
        reason = fetch_one(asset, dest)
        if reason is not None:
            raise SystemExit("%s cannot be used: %s" % (asset, reason))
        print("material %s: ready" % asset, flush=True)


def run_all(only):
    import torch
    from p17_bench30 import environment, keep_awake, step
    from p20_reserves import v2_config
    from ntc.mip_run import run_mip
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: run `python experiments/p27_friend.py check`")
    print("=== start (%s) on %s, torch %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), torch.cuda.get_device_name(0), torch.__version__), flush=True)
    fetch()
    keep_awake()
    failures = []
    todo = [r for r in specs() if not only or r["stage"] in only]
    for n, r in enumerate(todo):
        name = r["name"]
        if name in mine():
            print("skip %s (it has its record)" % name, flush=True)
            continue
        print("=== %s, run %d of %d: %s (%s loop)  %s" % (r["stage"], n + 1, len(todo), name, "fast" if r["fast"] else "frozen", time.strftime("%H:%M:%S")), flush=True)
        cfg = {**v2_config("textures/acg_%s/material.json" % r["asset"].lower(), name, r["seed"]), **(FAST if r["fast"] else {}),
               **r["cfg"], "env": environment()}
        tf32 = bool(cfg.get("tf32"))                                # TF32: matrix products with 10-bit mantissas inside the GPU
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        step(failures, name, run_mip, cfg)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    report()
    print("\nPlease send back these two files: %s and %s" % (RECORDS, LOG))
    sys.exit(1 if failures else 0)


def plan():
    done = mine()
    for stage in STAGES:
        rows = [r["name"] for r in specs() if r["stage"] == stage]
        left = [n for n in rows if n not in done]
        print("%-10s %d of %d runs have their record%s" % (stage, len(rows) - len(left), len(rows),
                                                             "" if not left else "; next: " + ", ".join(left[:3]) + (" ..." if len(left) > 3 else "")))


def report():
    theirs = {r["name"]: r for r in lines("results/runs_pc.jsonl")}
    done = mine()
    psnr = lambda r: [m["psnr_all"] for m in r["mips"]]  # noqa: E731
    print("\nComparison with the repository's PC (RTX 4080). Levels 0 to 5, all-channel PSNR in dB.")
    for stage in ("parity", "reproduce"):
        verdicts = []
        for name, asset, fast, names in [(r["name"], r["asset"], r["fast"], r["compare"]) for r in specs() if r["stage"] == stage]:
            if name not in done or any(n not in theirs for n in names):
                print("%s: %s" % (name, "no record here yet" if name not in done else "the repository has no record to compare with"))
                continue
            a, three = psnr(done[name]), [psnr(theirs[n]) for n in names]
            mean = [sum(t[k] for t in three) / 3 for k in range(6)]
            spread = [max(t[k] for t in three) - min(t[k] for t in three) for k in range(6)]
            diff = [a[k] - mean[k] for k in range(6)]
            inside = [abs(diff[k]) <= max(LIMIT, spread[k]) for k in range(6)]
            bits_ok = done[name]["bits"] == theirs[names[0]]["bits"]
            ok = inside[0] and bits_ok
            verdicts.append(ok)
            print("%s  (%s loop, %s)" % (name, "fast" if fast else "frozen", done[name]["config"]["env"]["gpu"]))
            print("  here            %s   %4.0f s" % ("  ".join("%6.2f" % v for v in a), done[name]["seconds"]))
            print("  PC, 3 seeds     %s   %4.0f s" % ("  ".join("%6.2f" % v for v in mean), sum(theirs[n]["seconds"] for n in names) / 3))
            print("  difference      %s" % "  ".join("%+6.2f" % v for v in diff))
            print("  limit           %s" % "  ".join("%6.2f" % max(LIMIT, s) for s in spread))
            print("  file size %s; level 0 %s; levels 1 to 5 inside the limit: %d of 5  ->  %s" % (
                "equal" if bits_ok else "NOT equal (%s against %s bits)" % (done[name]["bits"], theirs[names[0]]["bits"]),
                "inside the limit" if inside[0] else "OUTSIDE the limit", sum(inside[1:]), "reproduced" if ok else "NOT reproduced"))
        if verdicts:
            print("%s: %d of %d runs reproduced" % (stage, sum(verdicts), len(verdicts)))
    # The screenings: every variant against the v2 baseline of this computer, means of the seeds that are there.
    for group, variants in (("level4", LEVEL4), ("speed", SPEED)):
        for asset in SCREEN:
            def seeds_of(variant):
                return [done[n] for n in ("p27_%s_%s%s" % (asset.lower(), variant, seed_part(s)) for s in (0, 1, 2)) if n in done]
            base = seeds_of("v2fast")
            if not base or not any(seeds_of(v) for v in variants):
                continue
            mean = lambda runs, k: sum(psnr(r)[k] for r in runs) / len(runs)  # noqa: E731
            print("\n%s screening, %s: levels 0 to 5 in dB, then the difference to the v2 baseline of this computer" % (group, asset))
            print("  %-8s %5s %6s %5s  %s" % ("variant", "seeds", "bpp", "s", "level 0 to 5"))
            for variant in ["v2fast"] + list(variants):
                runs = seeds_of(variant)
                if not runs:
                    continue
                line = "  %-8s %5d %6.3f %5.0f  %s" % (variant, len(runs), runs[0]["bpp"], sum(r["seconds"] for r in runs) / len(runs),
                                                      " ".join("%6.2f" % mean(runs, k) for k in range(6)))
                if variant != "v2fast":
                    line += "   " + " ".join("%+5.2f" % (mean(runs, k) - mean(base, k)) for k in range(6))
                print(line)
    bad = [r["name"] for r in done.values() if any(w in json.dumps(r) for w in ("Users", "home/", "Documents"))]
    if bad:
        print("note: these records hold a path of this computer, tell the owner of the repository before you send them: " + ", ".join(bad))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["check"]:
        sys.exit(0 if check() else 1)
    if args == ["plan"]:
        plan()
    elif args == ["report"]:
        report()
    else:
        sys.stdout = Tee(sys.stdout, LOG)
        sys.stderr = Tee(sys.stderr, LOG)
        if not check():
            sys.exit(1)
        run_all([a for a in args if a in STAGES])
