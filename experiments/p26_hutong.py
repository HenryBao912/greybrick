"""P26: the frozen v2 and the headline recipe on six surfaces of the Unreal scene "Hutong After Rain", against ASTC.

Why: every test so far (8 development, 30 benchmark, 14 reserve materials) is from ambientCG. These six surfaces are
from another source: the scene this project started from. They are mostly assets from online libraries, stored in the
scene as 8K JPEG sources. scripts/hutong_extract.py makes textures/hts_<name>/ from them (2048x2048, not in git).
The seventh surface of the scene, the brick wall, is textures/hutong_wall, a development material; it is not in this test.

Usage, from the repo root:
  p26_hutong.py            every surface: v2 (seed 0), the headline recipe (seed 0), ASTC -exhaustive in five layouts
  p26_hutong.py plan       which runs have their record
Records: results/runs.jsonl (names p26_<surface>_v2 and p26_<surface>_d2) and results/astc_layout_runs.jsonl.
Resumable: a run that has its record is skipped.

Fixed before the first run (5 Dec 2026):
  - The recipes are the frozen v2 of experiments/p20_reserves.py (codec_a_v2, batch 65,536, scored from its files) and
    the headline recipe of experiments/p17_bench30.py (codec_a). No setting is changed for these surfaces.
  - One seed (seed 0). The level-0 seed spread of v2 was 0.01 to 0.25 dB on the reserves.
  - The measure: codec A v2 against ASTC (astcenc -exhaustive, the best of all 540 mixes of the five layouts), level 0,
    at v2's chain memory: the gain in dB per surface, its median, mean and range, and the count above ASTC. Second: the
    ASTC memory that reaches v2's level-0 quality, and v2 minus the headline recipe.
  - All six surfaces are reported, whatever the result. Three of them have no AO map; their AO is constant white, and
    the table marks them. The report runs one time, after the last record.
  - RTXNTC is not part of this run (it needs the PC). If it is run later, it is the same comparison as in P20.
"""
import json
import subprocess
import sys
import time

from p17_bench30 import codec_a, keep_awake, step
from p20_reserves import codec_a_v2, names_done

SURFACES = ["brickpavement02", "crackedconcrete", "greyrooftiles", "largegreytiles", "rocktilefloor", "woodpeelingpaint"]
ASTC_ENCODES = 9 * 6


def astc_done(material):
    try:
        return sum(1 for line in open("results/astc_layout_runs.jsonl") if json.loads(line)["material"] == material)
    except FileNotFoundError:
        return 0


def astc_layouts(material):
    r = subprocess.run([sys.executable, "experiments/p18_astc_layouts.py", material])
    if r.returncode != 0:
        raise RuntimeError("p18_astc_layouts.py ended with exit code %d" % r.returncode)


def main():
    if sys.argv[1:] == ["plan"]:
        done = names_done()
        for s in SURFACES:
            print("%-18s v2 %s  headline %s  astc %d of %d" % (s, "p26_%s_v2" % s in done, "p26_%s_d2" % s in done, astc_done("hts_" + s), ASTC_ENCODES))
        return
    keep_awake()
    failures = []
    for n, s in enumerate(SURFACES):
        material = "hts_" + s
        manifest = "textures/%s/material.json" % material
        print("=== %d of %d: %s  (%s)" % (n + 1, len(SURFACES), s, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        done = names_done()
        for name, function in (("p26_%s_v2" % s, codec_a_v2), ("p26_%s_d2" % s, codec_a)):
            if name in done:
                print("skip", name, "(it has its record)", flush=True)
                continue
            step(failures, name, function, manifest, name, 0)
        if astc_done(material) < ASTC_ENCODES:
            step(failures, "ASTC of " + material, astc_layouts, material)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
