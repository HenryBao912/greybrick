"""P17: the benchmark on the 30 materials of textures/bench30/selection.json. Three methods per material, frozen recipes.

Usage, from the repo root:
  p17_bench30.py                 every pick, in the order of the selection file
  p17_bench30.py ASSET...        only these picks (ambientCG ids, for example Tiles099)
  p17_bench30.py parity          the headline recipe on the hutong wall, seed 0, to compare a new training device with
                                 the Mac's run r1049. The record is named p17_parity_hutong2k_d2, not
                                 p12_6_chain_hutong2k_d2, so that scripts/headline_report.py keeps reading the Mac's runs.
  p17_bench30.py astc-parity     one -exhaustive chain mix of the hutong wall (the equal-memory mix of the headline
                                 table), compared with results/astc_exhaustive_mixes.json. Logs nothing.

For each material, in this order, so that a stopped run leaves complete rows:
  codec A   the headline recipe, exactly the config of experiments/p12_6_chain_decay.py with decay 2: one 64,64 decoder,
            8 channels, 2-bit first grid, 4-bit small grids, 96,000 steps, seeds 0, 1, 2. Files in out/<name>/, scored
            from the files. Records in results/runs.jsonl, names p17_bench30_<id>_d2[_seed<N>].
  ASTC      every texture at the six block sizes on levels 0 to 5 with astcenc -exhaustive, then all 216 mixes computed
            exactly, as experiments/p13_5_exhaustive_frontier.py does (the functions below are copies of that script's,
            which cannot be imported because it runs on import). The mixes go to results/bench30_astc_mixes.json in
            the form of results/astc_exhaustive_mixes.json; the six same-block rows go to results/runs.jsonl
            (method "astc_exhaustive", names p17_exh_<material>_<block>).
  RTXNTC    scripts/rtxntc_compare.py with its default settings (six rates, seed 1, 100,000 steps, our mip chain).
            Records continue results/rtxntc_runs.jsonl. Needs NTC_CLI in the environment (the path of ntc-cli);
            without it this step is skipped with a message.
Resumable: a codec A run whose name is in results/runs.jsonl, a material that is in the mixes file, and an RTXNTC run
that is in its record file are skipped. Env: SEEDS (default "0 1 2"), SKIP (any of "a", "astc", "rtxntc", to leave out).
The report is scripts/bench30_report.py.
"""
import itertools
import json
import math
import os
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from best import HUTONG_2K, QUALITY

sys.path.insert(0, ".")
from ntc import astc, metrics  # noqa: E402
from ntc.astc import roundtrip  # noqa: E402
from ntc.mip_run import run_mip  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import RUNS, get_material, log_run  # noqa: E402

BLOCKS, LEVELS, SIZE = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"], 6, 2048
MIXES = "results/bench30_astc_mixes.json"
psnr = lambda m: 10.0 * math.log10(1.0 / m)  # noqa: E731


def environment():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"torch": torch.__version__, "gpu": gpu}


def codec_a(manifest, name, seed):
    """The config of experiments/p12_6_chain_decay.py with decay 2 and the default steps and channels.
    "env" is extra: it only puts the torch version and the GPU name into the record."""
    return run_mip({"name": name, "ch": 8, "bits": 2, "low_bits": 4, "batch": 16384, "steps": 96000, "lr_grid": 0.06, "lr_mlp": 0.005,
                    "mip_decay": 2.0, "seed": seed, "save_folder": "out/" + name, **QUALITY, "material": manifest, "size": None,
                    "env": environment()})


def chain_bits(mix):
    """Bits of a full ASTC chain with these block sizes: 128 bits per block on every level, exact. (Copy of P13.5.)"""
    return sum(128 * math.ceil((SIZE >> k) / int(b.split("x")[0])) ** 2 for k in range(12) for b in mix)


def encode_all(material, mips, blocks=None, tag="bench30"):
    """enc[level][texture][block] = (bits, list of per-channel-group MSE). Packed holds roughness and AO. (Copy of P13.5;
    blocks = {"color": [...], "normal": [...], "packed": [...]} limits the encodes, default all six for each texture.)"""
    blocks = blocks or {t: BLOCKS for t in ("color", "normal", "packed")}
    enc = []
    for k in range(LEVELS):
        m = mips[k]
        packed = np.zeros(m.shape[:2] + (3,), np.uint8)
        packed[..., 0], packed[..., 1] = m[..., 7], m[..., 6]            # R = AO, G = roughness, as in ntc/astc.py
        work = "runs_cache/astc_exh_%s_%s/level%d" % (tag, material, k)
        level = {"color": {}, "normal": {}, "packed": {}}
        for b in blocks["color"]:
            c, cb = roundtrip(m[..., 0:3], b, "srgb", work, "color", "-exhaustive")
            level["color"][b] = (cb, [metrics.mse(m[..., 0:3], c)])
        for b in blocks["normal"]:
            n, nb = roundtrip(m[..., 3:6], b, "normal", work, "normal", "-exhaustive")
            level["normal"][b] = (nb, [metrics.mse(m[..., 3:6], n)])
        for b in blocks["packed"]:
            p, pb = roundtrip(packed, b, "linear", work, "packed", "-exhaustive")
            level["packed"][b] = (pb, [metrics.mse(m[..., 6], p[..., 1]), metrics.mse(m[..., 7], p[..., 0])])
        enc.append(level)
    return enc


def mix_level(enc, k, mix):
    """(bits, all-channel PSNR) of a mix (color, normal, packed) on level k: 3 + 3 + 1 + 1 channels, equal weight. (Copy of P13.5.)"""
    c, n, p = (enc[k][t][b] for t, b in zip(("color", "normal", "packed"), mix))
    return c[0] + n[0] + p[0], psnr((3 * c[1][0] + 3 * n[1][0] + p[1][0] + p[1][1]) / 8.0)


def astcenc_version():
    r = subprocess.run([astc.ASTCENC, "-version"], capture_output=True, text=True)
    return ((r.stdout or "").strip().splitlines() or ["unknown"])[0].strip()


def astc_frontier(material, manifest):
    """All 216 -exhaustive mixes of one material into the mixes file, six same-block rows into results/runs.jsonl."""
    mips = build_mips(get_material(manifest, None))
    assert mips[0].shape[0] == SIZE
    t0 = time.time()
    enc = encode_all(material, mips)
    seconds = round(time.time() - t0, 1)
    rows = []
    for mix in itertools.product(BLOCKS, repeat=3):
        bits, _ = mix_level(enc, 0, mix)
        assert sum(128 * math.ceil(SIZE / int(b.split("x")[0])) ** 2 for b in mix) == bits     # the bit count is exact
        rows.append({"mix": list(mix), "bpp": bits / SIZE ** 2, "chain_bpp": chain_bits(mix) / SIZE ** 2,
                     "psnr": [mix_level(enc, k, mix)[1] for k in range(LEVELS)]})
    version = astcenc_version()
    for b in BLOCKS:                                                    # the six same-block rows, logged for traceability
        bits, p0 = mix_level(enc, 0, (b, b, b))
        log_run({"method": "astc_exhaustive", "name": "p17_exh_%s_%s" % (material, b), "material": material, "resolution": SIZE,
                 "mip": "0 only", "device": "cpu (astcenc -exhaustive)", "bits": bits, "bpp": bits / SIZE ** 2, "psnr_all": p0,
                 "chain_bpp": chain_bits((b, b, b)) / SIZE ** 2, "psnr_levels": [mix_level(enc, k, (b, b, b))[1] for k in range(LEVELS)],
                 "bits_per_texture": {t: enc[0][t][b][0] for t in enc[0]}, "mse_color": enc[0]["color"][b][1][0],
                 "mse_normal": enc[0]["normal"][b][1][0], "mse_roughness": enc[0]["packed"][b][1][0], "mse_ao": enc[0]["packed"][b][1][1],
                 "astcenc": version, "seconds_all_encodes_of_material": seconds})
    dump = json.load(open(MIXES)) if os.path.exists(MIXES) else {}
    dump[material] = rows
    json.dump(dump, open(MIXES, "w"))
    print("ASTC -exhaustive: 216 mixes written for %s, %.0f s" % (material, seconds), flush=True)


def astc_parity():
    material = "hutong_wall"
    committed = json.load(open("results/astc_exhaustive_mixes.json"))[material]
    headline = [r for r in json.load(open("results/headline_report.json"))["rows"] if r["material"] == material][0]
    eq = max((m for m in committed if m["bpp"] <= headline["bpp"] * 1.01 * 0.75), key=lambda m: m["psnr"][0])  # the headline rule
    mix = tuple(eq["mix"])
    mips = build_mips(get_material(HUTONG_2K["material"], None))
    t0 = time.time()
    enc = encode_all(material, mips, dict(zip(("color", "normal", "packed"), ([b] for b in mix))), tag="parity")
    here = [mix_level(enc, k, mix)[1] for k in range(LEVELS)]
    print("%s, mix %s, %s, %.0f s for 18 encodes" % (material, " ".join(mix), astcenc_version(), time.time() - t0))
    print("level | this machine | results/astc_exhaustive_mixes.json | difference")
    for k in range(LEVELS):
        print("%5d | %.4f | %.4f | %+.4f dB" % (k, here[k], eq["psnr"][k], here[k] - eq["psnr"][k]))
    print("bits of level 0: %d here, %d in the file" % (mix_level(enc, 0, mix)[0], round(eq["bpp"] * SIZE ** 2)))


def keep_awake():
    """Windows only: ask the system not to go to sleep while this process runs. The request ends with the process;
    no power setting is changed."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def step(failures, label, function, *args):
    """One step of one material. A failure is printed and listed, and the benchmark goes on with the next step."""
    try:
        function(*args)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        failures.append(label)
        print("FAILED: %s" % label, flush=True)


def rtxntc(tool, material):
    r = subprocess.run([sys.executable, "scripts/rtxntc_compare.py", "--tool", tool, "--materials", material])
    if r.returncode != 0:
        raise RuntimeError("scripts/rtxntc_compare.py ended with exit code %d" % r.returncode)


def main():
    args = sys.argv[1:]
    if args == ["parity"]:
        codec_a(HUTONG_2K["material"], "p17_parity_hutong2k_d2", 0)
        return
    if args == ["astc-parity"]:
        astc_parity()
        return
    picks = json.load(open("textures/bench30/selection.json"))["picks"]
    unknown = [a for a in args if a not in picks]
    if unknown:
        raise SystemExit("not a pick of textures/bench30/selection.json: " + ", ".join(unknown))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0 1 2").split()]
    skip = os.environ.get("SKIP", "").split()
    tool = os.environ.get("NTC_CLI")
    print("device: %s" % environment(), flush=True)
    keep_awake()
    failures = []
    for n, asset in enumerate(args or picks):
        material = "acg_" + asset.lower()
        manifest = "textures/%s/material.json" % material
        print("=== %d of %d: %s  (%s)" % (n + 1, len(args or picks), asset, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
        done = {json.loads(line)["name"] for line in open(RUNS)}
        for seed in seeds:
            name = "p17_bench30_%s_d2%s" % (asset.lower(), "_seed%d" % seed if seed else "")
            if "a" in skip:
                continue
            if name in done:
                print("skip", name, "(already in results/runs.jsonl)", flush=True)
                continue
            step(failures, name, codec_a, manifest, name, seed)
        if "astc" not in skip:
            if os.path.exists(MIXES) and material in json.load(open(MIXES)):
                print("skip ASTC of %s (already in %s)" % (material, MIXES), flush=True)
            else:
                step(failures, "ASTC of " + material, astc_frontier, material, manifest)
        if "rtxntc" not in skip:
            if not tool:
                print("RTXNTC skipped: NTC_CLI is not set", flush=True)
            else:
                step(failures, "RTXNTC of " + material, rtxntc, tool, material)
    print("=== end (%s). Failed steps: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failures) or "none"), flush=True)


if __name__ == "__main__":
    main()
