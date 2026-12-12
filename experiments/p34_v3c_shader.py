"""P34: the two arms of P31 (v3c and v3sc) in the Metal decoder (shader/v2_bench.swift), checked against PyTorch and timed.

Why: P31 gave v3c and v3sc the decoder shapes of v2 and v3s so that they cost the same to decode, and both won their
clean test. But their decode time was never measured: P30 timed v2, v3 and v3s only. Here all five are timed in the
same session, with trained files, so the claim "v3c costs what v2 costs" is a measurement and not a count of multiplies.

The files: Rock035, a development material (not a material of a held-out set), seed 0, trained on this Mac with the
frozen loop of v2 (no CUDA here, so no fast loop and no TF32), as in P30. The v2, v3 and v3s files are those of P22 and
P30 (out/p22_rock035_v2, out/p30_rock035_v3, out/p30_rock035_v3s); their data folders are out/p30_data.
With KEY=hutong2k: the same for the hutong wall (also a development material), the material of the phone app's ASTC
files, for a phone run.

What is expected, written on 11 Dec 2026 before the first run of this script (times in half precision, the mean of the
two run orders; "equal" = within 3%, the limit that P22 used for v2 against the first recipe):
  v3c    equal to v2 in all four scenes. It has v2's decoder 64,48,32 at every level; the finer grids add no multiplies,
         but they change which grid cells a small level reads, so `plane` is the scene that could differ.
  v3sc   equal to v3s in full0 and wall (the same decoder 48,32,24 at levels 0 and 1). In wall12 (4 decodes with each
         decoder): below v2 and below v3s, near the mean of v2's wall12 and v3s's wall (P30: 51.0 and 32.0 ms, so
         about 41 to 42 ms). In plane: equal to v2 or below it.
  check  every record: 100% of the texels within 1 step of the PyTorch decode in float, as in P30.
If a line does not hold, it is reported as it is. No file is trained again and no shader setting changes to make it hold.

The first run (12 Dec 2026, 10:14, records r2379 to r2458, labels a and b) had the Mac in use: Music, Chrome and a
terminal were open, and the two orders differ by up to 20% where P30's differ by under 1%. It is kept and reported.
A second run, written on 12 Dec 2026 before it starts: the same command with TAGS=cd, with those programs closed and
nobody at the Mac. The same expected result, by the same rule (the mean of the two orders). The table also gives the
least frame time of the two records (gpu_ms_min), a second figure that was added after the first run was seen: there it
repeats P30's v2 times within 0.1%. Both runs and both figures are reported; the second run does not replace the first.

Usage, from the repo root:
  experiments/p34_v3c_shader.py train     the v3c and v3sc files: out/p34_<key>_v3c, out/p34_<key>_v3sc
                                          (env ARMS=v3c: only that one; the Unity project needs only the v3c file of the wall)
  experiments/p34_v3c_shader.py export    the data folders of the shader: out/p34_data/{v3c,v3sc}
  experiments/p34_v3c_shader.py run       check and time the five recipes, in one order and then in the reverse order
  experiments/p34_v3c_shader.py table     the times in half precision from the records: each order, the mean, against v2
                                          (env TAGS=cd for `run` and `table`: the labels of the second run; default ab)
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p17_bench30 import environment  # noqa: E402
from p20_reserves import v2_config  # noqa: E402
from p31_v3c import ARMS  # noqa: E402

from ntc.mip_run import run_mip  # noqa: E402

KEY = os.environ.get("KEY", "rock035")
MANIFEST = {"rock035": "textures/acg_rock035/material.json", "hutong2k": "textures/hutong_wall/material.json"}[KEY]
PART = "" if KEY == "rock035" else "_" + KEY
FOLDERS = {"v3c": "out/p34_%s_v3c" % KEY, "v3sc": "out/p34_%s_v3sc" % KEY}
DATA = {"v2": "out/p30_data%s/v2" % PART, "v3": "out/p30_data%s/v3" % PART, "v3s": "out/p30_data%s/v3s" % PART,
        "v3c": "out/p34_data%s/v3c" % PART, "v3sc": "out/p34_data%s/v3sc" % PART}
ORDER = ("v2", "v3c", "v3sc", "v3", "v3s")
SCENES = ("full0", "wall", "wall12", "plane")
RUNS = os.environ.get("NTC_RUNS", "results/runs.jsonl")
TAGS = os.environ.get("TAGS", "ab")   # the labels of the two run orders; the second run uses cd


def train():
    for arm in os.environ.get("ARMS", "v3c v3sc").split():
        name = "p34_%s_%s" % (KEY, arm)
        if os.path.exists(os.path.join(FOLDERS[arm], "header.json")):
            print("skip %s: %s is there" % (name, FOLDERS[arm]))
            continue
        cfg = {**v2_config(MANIFEST, name, 0), **ARMS[arm], "env": environment()}
        cfg["save_folder"] = FOLDERS[arm]
        run_mip(cfg)


def bench(*args):
    subprocess.run([sys.executable, "scripts/v2_shader_bench.py", *args], check=True, env={**os.environ, "PREFIX": "p34"})


def label(arm, tag):
    return "%s%s_%s" % (PART[1:] + "_" if PART else "", arm, tag)


def table():
    """The records of `run`: results/runs.jsonl, names p34_shader_<label>_<scene>_<real> (scripts/v2_shader_bench.py)."""
    ms, least, low = {}, {}, {}
    for line in open(RUNS):
        r = json.loads(line)
        for arm in ORDER:
            for tag in TAGS:
                for scene in SCENES:
                    if r.get("name") == "p34_shader_%s_%s_half" % (label(arm, tag), scene):
                        ms[arm, tag, scene] = r["gpu_ms_per_frame"]
                        low[arm, scene] = min(low.get((arm, scene), 1e9), r["gpu_ms_min"])
                    if r.get("name") == "p34_shader_%s_%s_float" % (label(arm, tag), scene):
                        least[arm] = min(least.get(arm, 1.0), r["share_within_1_of_python"])
    for arm in ORDER:
        if arm in least:
            print("%-6s float, least share of texels within 1 step of PyTorch over its records: %.4f%%" % (arm, 100 * least[arm]))
    print("%-6s %-7s %9s %9s %9s %8s %9s %8s" % ("recipe", "scene", "order " + TAGS[0], "order " + TAGS[1], "mean", "/ v2", "least", "/ v2"))
    for scene in SCENES:
        base = None
        for arm in ORDER:
            a, b = ms.get((arm, TAGS[0], scene)), ms.get((arm, TAGS[1], scene))
            if a is None or b is None:
                print("%-6s %-7s  no record" % (arm, scene))
                continue
            mean = (a + b) / 2
            base = mean if arm == "v2" else base
            print("%-6s %-7s %9.3f %9.3f %9.3f %8s %9.3f %8s" % (arm, scene, a, b, mean, "%.3f" % (mean / base) if base else "-",
                                                                low[arm, scene], "%.3f" % (low[arm, scene] / low["v2", scene]) if base else "-"))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "train":
        train()
    elif what == "export":
        for arm, folder in FOLDERS.items():
            bench("export", folder, DATA[arm])
    elif what == "run":
        frames = os.environ.get("FRAMES", "50")
        for tag, order in ((TAGS[0], ORDER), (TAGS[1], ORDER[::-1])):   # the second pass in the reverse order
            for arm in order:
                bench("run", DATA[arm], label(arm, tag), frames)
    elif what == "table":
        table()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
