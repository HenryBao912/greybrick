"""P20: the test on the reserve materials of textures/bench30/selection.json. Frozen recipes, no tuning on these materials.

The reserves are the materials that scripts/select_materials.py drew after the 30 picks. No method compressed them before
this test. The 30 picks are not a clean test for codec A v2, because v2 was designed after their results were known.
The materials of this test are the reserves with "ok" in textures/bench30/reserves_download.json (scripts/fetch_reserves.py),
in the order of the selection file. A reserve that failed the download check is not replaced.

Usage, from the repo root:
  p20_reserves.py                 every material of the test, in order
  p20_reserves.py ASSET...        only these (ambientCG ids, for example Ground042)
  p20_reserves.py plan            print which steps have their records and which do not. Runs nothing.
  p20_reserves.py check           compare the v2 config of this file with a P19 record of the candidate recipe. Runs nothing.

For each material, in this order, so that a stopped run leaves complete rows:
  v2        codec A v2, the candidate recipe of P19 (experiments/p19_grid_layouts.py with HIDDEN=64,48,32 FAR=2 HEAD=0.6,0.15
            and layout mix62): two latent layers, a 64,48,32 decoder, a second decoder for mip levels 2 and smaller, shares
            0.6 and 0.15 of a step for levels 0 and 1, 96,000 steps. Seeds 0, 1, 2. Names p20_<id>_v2[_seed<N>].
            65,536 texels per step (V2_BATCH below). Files in out/<name>/, scored from the files.
  headline  codec A, the headline recipe, exactly codec_a of experiments/p17_bench30.py (the function is imported).
            Seeds 0, 1, 2. Files in out/<name>/, scored from the files. Names p20_<id>_d2[_seed<N>].
  astc      experiments/p18_astc_layouts.py for the material: the nine textures of the five layouts, -exhaustive.
            Records in results/astc_layout_runs.jsonl.
  rtxntc    scripts/rtxntc_compare.py --int8 --keep-files: six rates, seed 1, 100,000 steps, our mip chain; each .ntc file
            scored with the FP8 and with the INT8 weights. Records in results/rtxntc_int8_runs.jsonl. Needs NTC_CLI in the
            environment (the path of ntc-cli); without it the step is not run, and the driver says so.
Env: SEEDS (default "0 1 2"). SKIP (any of "v2", "headline", "astc", "rtxntc") leaves steps out, so that two computers
can share the work: for example SKIP="headline astc" on the one and SKIP="v2 rtxntc" on the other.
Codec A records go to the file that NTC_RUNS names (ntc/run.py; default results/runs.jsonl).
Resumable: a codec A run whose name is in results/runs.jsonl, in results/runs_pc.jsonl or in the NTC_RUNS file is not made
again; the two scripts that the driver calls skip what is in their record files.
A step that fails is printed and listed, the driver goes on, and its exit code is 1.
The report is scripts/reserves_report.py.
"""
import json
import os
import subprocess
import sys
import time

from p17_bench30 import codec_a, environment, keep_awake, step

sys.path.insert(0, ".")
from ntc.mip_run import run_mip  # noqa: E402
from ntc.run import DEFAULTS, RUNS  # noqa: E402

SELECTION = "textures/bench30/selection.json"
DOWNLOAD = "textures/bench30/reserves_download.json"
RUN_FILES = ["results/runs.jsonl", "results/runs_pc.jsonl"]   # read only, to find runs that another computer made
STEPS_OF_A_MATERIAL = ("v2", "headline", "astc", "rtxntc")

# The batch size of v2 (texels per step). None = not fixed yet: the driver refuses to run v2.
# Fixed on 3 Dec 2026, before the first run on a reserve, and not changed after it: 65,536, the value RTXNTC uses.
# The probes on Tiles101 and Rock035 (c0037 to c0040) gave +0.77 and +0.23 dB at level 0 against 16,384, for 2% more
# time on the RTX 4080.
V2_BATCH = 65536
# v2 is written to out/<name>/ and scored from its files (ntc/mip_layers_container.py), as the headline recipe is.
# Set before the first run on a reserve, so that every v2 record of the test is scored in the same way.
SAVE_V2_FILES = True

# The candidate recipe, written out in full. `check` compares it with the config of a P19 record.
V2_LAYERS = [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4, "blend": False},     # layout mix62 of P19
             {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}]
V2 = {"layers": V2_LAYERS, "layout": "mix62", "hidden": [64, 48, 32], "act": "hardgelu", "weight_mode": "fp16",
      "far_from": 2, "mip_head": [0.6, 0.15], "mip_decay": 2.0, "steps": 96000, "lr_grid": 0.06, "lr_mlp": 0.005,
      "latent_init": None, "he_init": False, "center": False, "out_norm": False, "freeze_at": 0.0, "ste_from": 0.0}
P19_RECORD = "p19_tiles101_mix62_h64-48-32_far2_hd0.6-0.15"   # the candidate recipe on Tiles101, seed 0 (P19)
RATES = [1.67, 2.5, 3.75, 5.0, 6.67, 10.0]                   # DEFAULT_BPP of scripts/rtxntc_compare.py
ASTC_ENCODES = 9 * 6                                         # textures x block sizes of experiments/p18_astc_layouts.py


def v2_config(manifest, name, seed):
    cfg = {"name": name, **V2, "batch": V2_BATCH, "seed": seed, "material": manifest, "size": None}
    if SAVE_V2_FILES:
        cfg["save_folder"] = "out/" + name
    return cfg


def codec_a_v2(manifest, name, seed):
    """"env" is extra, as in experiments/p17_bench30.py: it only puts the torch version and the GPU name into the record."""
    return run_mip({**v2_config(manifest, name, seed), "env": environment()})


def subprocess_step(command):
    r = subprocess.run(command)
    if r.returncode != 0:
        raise RuntimeError("%s ended with exit code %d" % (command[1], r.returncode))


def astc_layouts(material):
    subprocess_step([sys.executable, "experiments/p18_astc_layouts.py", material])


def rtxntc(tool, material):
    subprocess_step([sys.executable, "scripts/rtxntc_compare.py", "--tool", tool, "--int8", "--keep-files", "--materials", material])


def materials_of_the_test():
    """The reserves that passed the download check, in the order of the selection file."""
    reserves = json.load(open(SELECTION))["reserves"]
    if not os.path.exists(DOWNLOAD):
        raise SystemExit("%s is not there: run scripts/fetch_reserves.py first" % DOWNLOAD)
    rows = json.load(open(DOWNLOAD))["reserves"]
    if [r["asset"] for r in rows] != reserves:
        raise SystemExit("%s does not list the reserves of %s in its order" % (DOWNLOAD, SELECTION))
    return [r["asset"] for r in rows if r["status"] == "ok"]


def names_done():
    """Every run name in the codec A record files of the two computers and in the file that NTC_RUNS names."""
    done = set()
    for path in sorted(set(RUN_FILES + [RUNS])):
        if os.path.exists(path):
            done |= {json.loads(line)["name"] for line in open(path) if line.strip()}
    return done


def run_names(asset, seeds):
    key = asset.lower()
    return {"v2": ["p20_%s_v2%s" % (key, "_seed%d" % s if s else "") for s in seeds],
            "headline": ["p20_%s_d2%s" % (key, "_seed%d" % s if s else "") for s in seeds]}


def plan(assets, seeds):
    done = names_done()
    lines = lambda path: [json.loads(line) for line in open(path) if line.strip()] if os.path.exists(path) else []  # noqa: E731
    astc = {(r["material"], r["texture"], r["block"]) for r in lines("results/astc_layout_runs.jsonl")}
    ntc = {r["name"] for r in lines("results/rtxntc_int8_runs.jsonl")}
    print("V2_BATCH = %s, SAVE_V2_FILES = %s, seeds %s" % (V2_BATCH, SAVE_V2_FILES, seeds))
    print("%-22s %-10s %-10s %-10s %-10s" % ("material", "v2", "headline", "astc", "rtxntc"))
    for asset in assets:
        material, names = "acg_" + asset.lower(), run_names(asset, seeds)
        print("%-22s %-10s %-10s %-10s %-10s" % (
            asset, "%d of %d" % (sum(n in done for n in names["v2"]), len(seeds)),
            "%d of %d" % (sum(n in done for n in names["headline"]), len(seeds)),
            "%d of %d" % (sum(1 for key in astc if key[0] == material), ASTC_ENCODES),
            "%d of %d" % (sum("rtxntc_%s_b%g_seed1" % (material, rate) in ntc for rate in RATES), len(RATES))))


def check():
    """The v2 config of this file against the config of the P19 record of the candidate recipe. Exit code 1 on a difference."""
    from p19_grid_layouts import LAYOUTS
    found = [json.loads(line) for path in RUN_FILES if os.path.exists(path) for line in open(path) if '"%s"' % P19_RECORD in line]
    found = [r for r in found if r["name"] == P19_RECORD]
    if not found:
        raise SystemExit("no record with the name %s in %s" % (P19_RECORD, " or ".join(RUN_FILES)))
    record = found[-1]
    theirs = record["config"]
    mine = {**DEFAULTS, **v2_config(theirs["material"], theirs["name"], theirs["seed"])}
    differ = sorted(k for k in set(mine) | set(theirs) if mine.get(k, "(no key)") != theirs.get(k, "(no key)"))
    print("record %s %s, %.4f chain bpp, batch %s" % (record["run_id"], record["name"], record["bpp"], theirs["batch"]))
    print("layout mix62 of experiments/p19_grid_layouts.py is V2_LAYERS: %s" % (LAYOUTS["mix62"] == V2_LAYERS))
    for k in differ:
        print("differs: %-12s this file %s, the record %s" % (k, mine.get(k, "(no key)"), theirs.get(k, "(no key)")))
    allowed = {"batch"} | ({"save_folder"} if SAVE_V2_FILES else set())
    ok = LAYOUTS["mix62"] == V2_LAYERS and set(differ) <= allowed
    print("check: %s (a difference in the batch size is permitted: V2_BATCH = %s)" % ("ok" if ok else "NOT OK", V2_BATCH))
    sys.exit(0 if ok else 1)


def main():
    args = sys.argv[1:]
    if args == ["check"]:
        check()
    seeds = [int(s) for s in os.environ.get("SEEDS", "0 1 2").split()]
    skip = os.environ.get("SKIP", "").split()
    unknown = [s for s in skip if s not in STEPS_OF_A_MATERIAL]
    if unknown:
        raise SystemExit("SKIP has a word that is not one of %s: %s" % (" ".join(STEPS_OF_A_MATERIAL), " ".join(unknown)))
    test = materials_of_the_test()
    if args == ["plan"]:
        plan(test, seeds)
        return
    unknown = [a for a in args if a not in test]
    if unknown:
        raise SystemExit("not a material of the test (%s): %s" % (DOWNLOAD, ", ".join(unknown)))
    assets = args or test
    for asset in assets:                                     # every input must be there before the first run
        manifest = "textures/acg_%s/material.json" % asset.lower()
        maps = [m["file"] for m in json.load(open(manifest))["maps"].values()]
        absent = [f for f in maps if not os.path.exists(os.path.join(os.path.dirname(manifest), f))]
        if absent:
            raise SystemExit("%s: no file %s. Run scripts/fetch_reserves.py." % (asset, ", ".join(absent)))
    if "v2" not in skip and V2_BATCH is None:
        raise SystemExit("V2_BATCH is not fixed yet (the top of this file). Fix it, or leave v2 out with SKIP=v2.")
    tool = os.environ.get("NTC_CLI")
    print("device: %s   records: %s   skip: %s" % (environment(), RUNS, " ".join(skip) or "nothing"), flush=True)
    keep_awake()
    failures = []
    for n, asset in enumerate(assets):
        material = "acg_" + asset.lower()
        manifest = "textures/%s/material.json" % material
        print("=== %d of %d: %s  (%s)" % (n + 1, len(assets), asset, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        done, names = names_done(), run_names(asset, seeds)
        for which, function in (("v2", codec_a_v2), ("headline", codec_a)):
            if which in skip:
                continue
            for name, seed in zip(names[which], seeds):
                if name in done:
                    print("skip", name, "(it has its record)", flush=True)
                    continue
                step(failures, name, function, manifest, name, seed)
        if "astc" not in skip:
            step(failures, "ASTC of " + material, astc_layouts, material)
        if "rtxntc" not in skip:
            if not tool:
                print("RTXNTC not run: NTC_CLI is not set", flush=True)
                failures.append("RTXNTC of %s (NTC_CLI is not set)" % material)
            else:
                step(failures, "RTXNTC of " + material, rtxntc, tool, material)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
