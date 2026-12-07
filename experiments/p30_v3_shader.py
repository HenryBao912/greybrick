"""P30: the two v3 arms of P29 in the Metal decoder (shader/v2_bench.swift), checked against PyTorch and timed.

Why: no shader read a v3 file before this. v3 adds two things that a shader must do: finer grids for the mip levels from 4
on ("fine_from" of a layer: a cell can then cover half a texel of an odd level), and a decoder of another size for the
small levels ("hidden_far"). Arm B (v3s) also has a smaller decoder for levels 0 and 1. P24 timed that decoder shape with
an untrained file; here it is timed with a trained one, in the same session as v2 and v3.

The files: Rock035, a development material (not a material of a held-out set), seed 0, trained on this Mac with the
frozen loop of v2 (no CUDA here, so no fast loop and no TF32). The v2 file is out/p22_rock035_v2 (P22, r2153).
With KEY=hutong2k: the same for the hutong wall (also a development material), the material of the phone app's ASTC
files, for the phone run. Its v2 file is out/p22_hutong2k_v2.

Usage, from the repo root:
  experiments/p30_v3_shader.py train      the v3 and v3s files of Rock035: out/p30_rock035_v3, out/p30_rock035_v3s
  experiments/p30_v3_shader.py export     the data folders of the shader: out/p30_data/{v2,v3,v3s}
  experiments/p30_v3_shader.py run        check and time the three recipes, in that order and then in the reverse order
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p17_bench30 import environment  # noqa: E402
from p20_reserves import v2_config  # noqa: E402
from p29_v3 import ARMS  # noqa: E402

from ntc.mip_run import run_mip  # noqa: E402

KEY = os.environ.get("KEY", "rock035")
MANIFEST = {"rock035": "textures/acg_rock035/material.json", "hutong2k": "textures/hutong_wall/material.json"}[KEY]
FOLDERS = {"v2": "out/p22_%s_v2" % KEY, "v3": "out/p30_%s_v3" % KEY, "v3s": "out/p30_%s_v3s" % KEY}
DATA = "out/p30_data" + ("" if KEY == "rock035" else "_" + KEY)


def train():
    for arm in ("v3", "v3s"):
        name = "p30_%s_%s" % (KEY, arm)
        if os.path.exists(os.path.join(FOLDERS[arm], "header.json")):
            print("skip %s: %s is there" % (name, FOLDERS[arm]))
            continue
        cfg = {**v2_config(MANIFEST, name, 0), **ARMS[arm], "env": environment()}
        cfg["save_folder"] = FOLDERS[arm]
        run_mip(cfg)


def bench(*args):
    subprocess.run([sys.executable, "scripts/v2_shader_bench.py", *args], check=True)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "train":
        train()
    elif what == "export":
        for arm, folder in FOLDERS.items():
            bench("export", folder, DATA + "/" + arm)
    elif what == "run":
        frames = os.environ.get("FRAMES", "50")
        for tag, order in (("a", ("v2", "v3", "v3s")), ("b", ("v3s", "v3", "v2"))):   # the second pass in the reverse order
            for arm in order:
                bench("run", DATA + "/" + arm, "%s%s_%s" % ("" if KEY == "rock035" else KEY + "_", arm, tag), frames)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
