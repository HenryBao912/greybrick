"""P36b: what does v3c lose in quality when it is trained for the fast 8-bit decoder of P36a?

Why: P36a timed six versions of the decoder on an RTX 4090. One is fast: 8-bit integer weights and 8-bit integer
values between the layers, through cooperative vectors (0.58 ms for a 2048 chain, where the float shader takes 3.95 ms
and RTXNTC 0.30 ms). That decoder was not trained: the weights were the float weights of the file, rounded, and level 0
of Rock035 fell from 32.10 dB to 30.82 dB. The quality results of this repo (the clean tests against RTXNTC) are all
with float weights. RTXNTC's numbers are with its 8-bit weights. So the open question is how much of the 1.28 dB comes
back when the 8-bit arithmetic is in the training loop (ntc/q8.py; cfg["q8"] in ntc/mip_layers.py).

What runs, written on 14 Dec 2026 before the first run. One material (Rock035, the material of P36a, a development
material), 2048x2048, seed 0, on the Mac with the plain training loop. The reference is the float v3c file of P34:
record r2376, same material, same seed, same machine, same loop (level 0: 32.10 dB, level 4: 46.64 dB, 4.672 bpp).

  start   the v3c file of P34, its decoders rounded to the 8-bit scheme, no training step. This is P36a's untrained
          decoder again (the cuts of the hidden layers come from another sample, so it can differ a little from 30.82).
  tune    the same file. The latents stay as they are. The two decoders train on for 9,600 steps (10% of a run) with
          the 8-bit scheme in the loop, learning rate 0.001 with the cosine schedule. The cheap repair: an existing
          file gets an 8-bit decoder in a few minutes.
  full    the v3c recipe from the start, all 96,000 steps, same seed. The 8-bit scheme is switched on at half of the
          steps ("q8": {"from": 0.5}) and the latents and the decoders train on together.

In every arm the cut of each hidden layer is the largest value of that layer on a sample of texels at the moment the
8-bit scheme is switched on. No setting here was tried before: there was no run to choose them from.

THE RULE. Primary figure: level 0 PSNR (all 8 channels) of `full` minus r2376. Loss = r2376 - full.
  Loss at most 0.2 dB: 8-bit arithmetic costs almost nothing here.
  Above 0.2 and at most 0.6 dB: a small cost.
  Above 0.6 dB: a large cost. It is about half of v3c's median margin over RTXNTC at level 0 (+1.25 dB, third clean
  test), so the quality result would not carry over to the fast decoder.
`start`, `tune`, levels 1 to 5 and the stored size are reported next to it, whatever they show. One seed: a difference
under 0.1 dB is not a difference.

THE CHECK. A file of this experiment is scored in PyTorch (ntc/q8.py). The same file is then decoded by the shader of
P36a in mode 2 (packed 8-bit dot products; it runs on the Mac through MoltenVK) with the integers of the file. The
shader output must be at least 50 dB from the PyTorch decode over the whole chain, as in P36a, and its level 0 PSNR
against the original is reported next to PyTorch's. That shows that the decoder that was timed in P36a (modes 2 and 3
use the same numbers) gives the quality that is reported here.

WHAT I EXPECT (guesses, written before the run): start 30.6 to 31.0 dB; tune 31.5 to 31.9 dB (a loss of 0.2 to 0.6);
full 31.8 to 32.05 dB (a loss of 0.05 to 0.3), so "almost nothing" or the low end of "a small cost". Level 4 loses
about as much as level 0. Reasons: in P4, 8-bit weights alone cost a 64,64 decoder 0.02 dB after training; the new part
is the 8-bit values between the layers, and RTXNTC trains with them too.

What this is not: a result for the codec. It is one development material and one seed. A claim needs the eight
development materials first, and then a clean test of the 8-bit recipe against RTXNTC on new materials.

SECOND ROUND, written on 14 Dec 2026 after the first round was seen (r2539 to r2541) and before any run of it.
The first round: full 31.74 dB at level 0 (a loss of 0.37 dB, "a small cost") and 44.89 dB at level 4 (a loss of
1.76 dB, which I did not expect). I then took the scheme apart on the two files, with no training (an analysis after
the fact, not a result; the numbers are level 0 / level 4):
  the float file, no rounding 32.10 / 46.64; its weights rounded 31.79 / 45.19; its layer values rounded
  31.17 / 37.07; its input codes rounded 32.09 / 46.56.
  the file of `full`, with no rounding at decode time 31.79 / 45.68; with the scheme 31.74 / 44.89.
So the input codes cost nothing. At level 0 the loss is the 8-bit weights, and half of the training did not bring it
back (31.79 before and after). At level 4 about half of the loss is the 8-bit values between the layers; their codes
use the range -16..127 of -127..127, because HardGELU is never below -0.375.
Two more arms, each with one change against `full`, same material, seed, machine and loop:
  full0   the 8-bit scheme from the first step ("q8": {"from": 0.0}), so that the weights never grow outside it
  whole   the values between the layers use the whole 8-bit range ("whole": True, ntc/q8.py): half the step. The
          shader subtracts a stored zero point (0 in every earlier file). Mode 2 is checked on the Mac as before;
          mode 3 (cooperative vectors) has the same change and is NOT run or timed with it until the next pod.
The rule of the second round. Each arm against `full` (r2541), level 0 and level 4. A change goes into the 8-bit
recipe for the eight development materials if it gains at least 0.1 dB at level 0, or at least 0.3 dB at level 4 with
no loss over 0.1 dB at level 0. One seed: a difference under 0.1 dB at level 0 is not a difference. The check is the
shader check of the first round. The primary figure of P36b stays the one of the first round.
Guesses: full0 is 0.0 to 0.15 dB above full at level 0, and I am not sure of the sign; whole is 0.0 to 0.1 dB above
full at level 0 and 0.3 to 0.7 dB above it at level 4.

Usage, from the repo root (Mac, needs PyTorch):
  p36b_q8_train.py train     the arms (an arm with a file is skipped); records go to results/runs.jsonl
  p36b_q8_train.py check     the shader check of every arm that has a file; lines go to results/logs/p36b_check.jsonl
  p36b_q8_train.py table     the table and the lines of the rules
Env: ARMS (default "start tune full"; the second round: "full0 whole").
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import p35_vulkan_decode as p35  # noqa: E402
import p36_fast_decode as p36  # noqa: E402

MATERIAL, KEY, SIZE, SEED = "textures/acg_rock035/material.json", "rock035", 2048, 0
FLOAT_RUN, FLOAT_FOLDER = "r2376", "out/p34_rock035_v3c"
ARMS = {
    "start": {"init_from": FLOAT_FOLDER, "steps": 0, "q8": {"from": 0.0}},
    "tune": {"init_from": FLOAT_FOLDER, "steps": 9600, "lr_mlp": 0.001, "q8": {"from": 0.0}},
    "full": {"q8": {"from": 0.5}},
    "full0": {"q8": {"from": 0.0}},                       # second round
    "whole": {"q8": {"from": 0.5, "whole": True}},        # second round
}
ASKED = os.environ.get("ARMS", "start tune full").split()
CHECK_LOG = "results/logs/p36b_check.jsonl"


def name_of(arm):
    return "p36b_%s_q8_%s" % (KEY, arm)


def folder_of(arm):
    return "out/" + name_of(arm)


def data_of(arm):
    return "out/p36b_data/" + arm


def train():
    from ntc import presets
    from ntc.mip_run import run_mip
    for arm in ASKED:
        if os.path.exists(os.path.join(folder_of(arm), "header.json")):
            print("skip %s: %s has a file" % (arm, folder_of(arm)), flush=True)
            continue
        cfg = {**presets.recipe("v3c"), **ARMS[arm], "name": name_of(arm), "material": MATERIAL, "size": SIZE, "seed": SEED,
               "save_folder": folder_of(arm)}
        run_mip(cfg)


# ---- the shader check ---------------------------------------------------------------------------------------------------
def q8_layers(data, far, hmax, dims, whole=False):
    """The stored integers of one decoder, from the file's weights (32-bit floats that hold w_q * step exactly):
    (w_q, bias_q, scale, inv_step, zero) per layer. zero: the zero point of the codes that the layer writes; the
    bias_q of the next layer holds zero * (the sum of its w_q row)."""
    from ntc import q8
    flat = np.fromfile(os.path.join(data, "far.f32" if far else "near.f32"), "<f4").astype(np.float64)
    out, at, step_in, zero_in = [], 0, 1.0 / 127.0, 0.0
    for i, (ni, no) in enumerate(zip(dims[:-1], dims[1:])):
        w = flat[at:at + no * ni].reshape(no, ni)
        b = flat[at + no * ni:at + no * ni + no]
        at += no * ni + no
        step_w = np.abs(w).max(1) / 127.0
        step_w[step_w == 0] = 1.0
        w_q, b_q = np.rint(w / step_w[:, None]), np.rint(b / (step_w * step_in))
        assert np.abs(w_q).max() <= 127 and np.abs(b_q).max() < 2 ** 30
        assert np.abs(w_q * step_w[:, None] - w).max() < 1e-4 * step_w.max(), "the weights of the file are not 8-bit numbers"
        b_q = b_q + zero_in * w_q.sum(1)                              # the inputs are codes + zero_in
        last = i == len(dims) - 2
        step_h, lo, _ = (None, 0.0, 0.0) if last else q8.codes_of(hmax[i], whole)
        zero = 0.0 if last or not whole else lo + 127.0
        out.append((w_q.astype(np.int8), b_q.astype(np.int32), (step_w * step_in).astype(np.float32),
                    np.float32(0.0 if last else 1.0 / step_h), np.float32(zero)))
        step_in, zero_in = step_h, zero
    assert at == flat.size
    return out


def check_file(label, name, folder, data, spv, original, size, log):
    """The shader check of one 8-bit file (also used by experiments/p36c_q8_dev.py). original: level 0 of the
    material as bytes. Returns the line that goes into the log."""
    from v2_shader_bench import export as export_data
    q8_cfg = json.load(open(os.path.join(folder, "header.json")))["cfg"]["q8"]
    hmax, whole = q8_cfg["hmax"], bool(q8_cfg.get("whole"))
    if not os.path.exists(os.path.join(data, "meta.json")):
        export_data(folder, data)                         # latents and weights for the shader, as for every other file
    p35.FILES[label], p35.RECIPES = (folder, data), [label]
    p35.export()                                          # py_chain.u8: the PyTorch decode of every level (8-bit scheme)
    meta = p35.meta_of(label)
    dims = [[meta["in_dim"]] + list(meta["hidden"]) + [8], [meta["in_dim"]] + list(meta["hidden_far"]) + [8]]
    blob, base = b"", []
    for far in (0, 1):
        base.append(len(blob) // 4)
        for w_q, b_q, scale, inv, zero in q8_layers(data, bool(far), hmax[far], dims[far], whole):
            blob += w_q.tobytes() + b_q.astype("<i4").tobytes() + scale.astype("<f4").tobytes() + np.array([inv, zero, 0, 0], "<f4").tobytes()
    open(os.path.join(data, "i8_src.bin"), "wb").write(blob)
    os.makedirs(spv, exist_ok=True)
    for k in range(meta["n_levels"]):
        d = p35.defines(label, "float", k)
        del d["HALF"], d["WBASE"]
        far = int(k >= meta["far_from"])
        d.update({"FAR": far, "MODE": 2, "QBASE": base[far]})
        subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "-S", "comp", "--quiet"]
                       + ["-D%s=%d" % kv for kv in d.items()] + [p36.SHADER, "-o", os.path.join(spv, "level_%d.spv" % k)], check=True)
    out = os.path.join(data, "vk_i8.u8")
    r = subprocess.run([p35.BINARY, data, spv, "float", str(meta["size"]), str(meta["n_levels"]), "3", out, os.path.join(data, "i8_src.bin")],
                       capture_output=True, text=True, env=p35.vk_env())
    if r.returncode != 0:
        raise RuntimeError("vk_bench %s: %s" % (label, (r.stderr or r.stdout).strip()))
    got = np.fromfile(out, np.uint8)
    os.remove(out)
    py = np.fromfile(os.path.join(data, "py_chain.u8"), np.uint8)
    diff = np.abs(got.astype(np.int16) - py.astype(np.int16))
    level0 = size * size * 8
    rec = {"name": name, "arm": label, "device": json.loads(r.stdout.strip().splitlines()[-1])["device"],
           "psnr_shader_to_pytorch": p36.psnr(got, py), "share_equal": float((diff == 0).mean()),
           "share_within_1": float((diff <= 1).mean()), "max_diff": int(diff.max()),
           "level0_psnr_shader": p36.psnr(got[:level0], original), "level0_psnr_pytorch": p36.psnr(py[:level0], original)}
    rec["passed"] = rec["psnr_shader_to_pytorch"] >= 50.0
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")
    print("%-6s shader (%s) against PyTorch: %.2f dB, %.4f%% equal, largest difference %d: %s. Level 0 against the original: "
          "shader %.3f dB, PyTorch %.3f dB" % (label, rec["device"], rec["psnr_shader_to_pytorch"], 100 * rec["share_equal"], rec["max_diff"],
                                              "passed" if rec["passed"] else "CHECK FAILED", rec["level0_psnr_shader"], rec["level0_psnr_pytorch"]), flush=True)
    return rec


def level0_of(material, size):
    from ntc.data import load_material
    from ntc.mips import build_mips
    return np.asarray(build_mips(load_material(material, size)[0])[0], np.uint8).ravel()


def check():
    original = level0_of(MATERIAL, SIZE)
    for arm in ASKED:
        if not os.path.exists(os.path.join(folder_of(arm), "header.json")):
            print("no file for %s" % arm)
            continue
        check_file(arm, name_of(arm), folder_of(arm), data_of(arm), os.path.join("out/p36b_spv", arm), original, SIZE, CHECK_LOG)


def table():
    recs = {}
    for line in open("results/runs.jsonl"):
        if '"%s"' % FLOAT_RUN in line or "p36b_" in line:
            r = json.loads(line)
            if r.get("run_id") == FLOAT_RUN:
                recs["float"] = r
            elif r.get("name", "").startswith("p36b_%s_q8_" % KEY):
                recs[r["name"].rsplit("_", 1)[1]] = r               # the last record of an arm
    checks = {}
    if os.path.exists(CHECK_LOG):
        for line in open(CHECK_LOG):
            c = json.loads(line)
            checks[c["arm"]] = c
    ref = recs["float"]
    print("%-6s %-6s %7s  %s  %s" % ("arm", "record", "bpp", "PSNR by level 0 to 5, dB".ljust(47), "level 0 against float; the shader check"))
    for arm in ["float"] + list(ARMS):
        if arm not in recs:
            continue
        r = recs[arm]
        per = "  ".join("%6.2f" % m["psnr_all"] for m in r["mips"])
        c = checks.get(arm)
        word = "" if arm == "float" else "%+.2f dB; %s" % (
            r["mips"][0]["psnr_all"] - ref["mips"][0]["psnr_all"],
            "no check yet" if c is None else "check %s (%.1f dB to PyTorch, shader level 0 %.2f dB)" % (
                "passed" if c["passed"] else "FAILED", c["psnr_shader_to_pytorch"], c["level0_psnr_shader"]))
        print("%-6s %-6s %7.3f  %s  %s" % (arm, r["run_id"], r["bpp"], per, word))
    if "full" in recs:
        loss = ref["mips"][0]["psnr_all"] - recs["full"]["mips"][0]["psnr_all"]
        word = "8-bit arithmetic costs almost nothing here" if loss <= 0.2 else "a small cost" if loss <= 0.6 else "a large cost"
        print("\nthe rule: level 0, float %.2f dB, full %.2f dB, loss %.2f dB: %s" % (
            ref["mips"][0]["psnr_all"], recs["full"]["mips"][0]["psnr_all"], loss, word))
        print("level 4: float %.2f dB, full %.2f dB, loss %.2f dB" % (
            ref["mips"][4]["psnr_all"], recs["full"]["mips"][4]["psnr_all"], ref["mips"][4]["psnr_all"] - recs["full"]["mips"][4]["psnr_all"]))
        for arm in ("full0", "whole"):
            if arm not in recs:
                continue
            d0 = recs[arm]["mips"][0]["psnr_all"] - recs["full"]["mips"][0]["psnr_all"]
            d4 = recs[arm]["mips"][4]["psnr_all"] - recs["full"]["mips"][4]["psnr_all"]
            takes = d0 >= 0.1 or (d4 >= 0.3 and d0 >= -0.1)
            print("second round, %s against full: level 0 %+.2f dB, level 4 %+.2f dB: %s" % (
                arm, d0, d4, "it goes into the 8-bit recipe" if takes else "it does not go into the 8-bit recipe"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"train": train, "check": check, "table": table}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
