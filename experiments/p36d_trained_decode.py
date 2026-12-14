"""P36d: the time of the fast decoder with a TRAINED 8-bit file, on an RTX 4090.

Why: P36a timed the fast decoder (8-bit integers through cooperative vectors, `cvi8`) at 0.58 ms for a 2048 chain,
1.9 times slower than RTXNTC. Its weights were the float file's weights rounded to 8 bits: fast, but not a file that
anyone would use. P36b then trained a file for that arithmetic (arm `full`, record r2541, 31.74 dB at level 0 of
Rock035), and its shader check ran on the Mac only, with the packed integer version. The trained file has not run
through cooperative vectors, and it has no time on the RTX 4090. This experiment gives it one. It trains nothing and
changes no file format.

What is timed, written on 14 Dec 2026 before any of it ran on an NVIDIA GPU. The work, the timer and the session are
those of P35 and P36a: every texel of the 2048 chain of Rock035 decoded one time into RGBA8 textures, one compute pass
per level, two GPU timestamps, the median of 100 passes after 10 warm-up passes, one RTX 4090 pod, two rounds (codec A
then RTXNTC, then RTXNTC then codec A; the labels are e and f, because a to d are the rounds of P35 and P36a in the
same record file). The ways:

  half, float  the plain shader of P35 with the float file of P34 (v3c, r2376), timed again in this session
  cvi8         the way of P36a, timed again: the float file's weights rounded to 8 bits, NOT trained
  cvi8t        the same shader and the same driver path with the trained file of P36b (out/p36b_rock035_q8_full)
  i8t          the trained file with packed 8-bit dot products and no cooperative vectors (the version of the Mac check)
  RTXNTC       the .ntc file of P35 at 3.75 bpp (the same file), with CoopVec and with --no-coopVec

THE RULE. The whole chain; the figure of a way is the mean of its two medians. All figures are of this session.
  R1 (the primary figure): cvi8t against the fastest RTXNTC way. Ratio = codec A / RTXNTC. Below 0.9 codec A is
      faster, 0.9 to 1.1 level, above 1.1 codec A is slower by that ratio.
  R2: cvi8t against cvi8. From 0.9 to 1.1: training does not change the speed, and the 0.58 ms of P36a holds for a
      trained file. Outside: it does change it, and the trained figure is the one that counts.
  Also reported, whatever they show: half against cvi8t, i8t against RTXNTC without CoopVec, level 0 alone, and this
  session's half, cvi8 and RTXNTC against those of P36a (3.95, 0.58 and 0.30 ms).
  Nothing is changed after the run, whatever the result. The quality of the trained recipe is not the subject here:
  P36c measured it, and by its rule the recipe is not ready for a clean test.

THE CHECK. Each way's output on the pod is compared with a reference that is made on the Mac before the pod starts:
  float        the PyTorch decode of the float file: every value within 1 step of 255, as in P35. Half: reported.
  cvi8         the numpy copy of P36a (sim_i8): at least 50 dB (P36a had 75.9 dB)
  cvi8t, i8t   the PyTorch decode of the trained file (its own 8-bit arithmetic): at least 50 dB over the chain, and the
               level 0 PSNR of the shader output against the original within 0.01 dB of the record r2541
A way that fails its check has no time reported as a result. A way that does not run or fails its check on the pod can
be repaired there, and the repair is reported. A way that passed is not changed after its first timed run. cvi8 and
cvi8t cannot run on the Mac (MoltenVK has no cooperative vectors); float and i8t are checked on the Mac first.
RTXNTC: the level-0 images of the timed run are scored, as in P35.

WHAT I EXPECT (guesses, written before the run). cvi8t 0.55 to 0.62 ms. R1: slower by 1.8 to 2.1 times. R2: within 5%
(the layers, the types and the shader are the same; only the numbers differ). i8t 2.4 to 2.7 ms. The check of cvi8t:
78 to 84 dB against PyTorch (the Mac's packed version has 80.8 dB), level 0 at 31.74 dB.

What this is not: a new recipe, a claim about quality, or a timing of any GPU but the RTX 4090.

Usage, from the repo root:
  p36d_trained_decode.py export    (Mac, needs PyTorch) the layout file, the original level 0 and info.json: out/p36d_data
  p36d_trained_decode.py build     compile shader/vk_bench.cpp and the SPIR-V of every way and level (out/p36d_spv)
  p36d_trained_decode.py check     run each way a few passes and compare with its reference; nothing is recorded
  p36d_trained_decode.py pack      (Mac) out/p36d_pack.tgz: all that the pod needs (see scripts/pod_p36d.sh)
  p36d_trained_decode.py run       (pod) the two rounds; records go to results/vk_decode_runs.jsonl (after those of P36a)
  p36d_trained_decode.py table     the table and the lines of the rule, from the records
Env: WAYS (default: all that the GPU can run), FRAMES (100), NTC_CLI (path of ntc-cli), NOLOG=1 (no record).
`build`, `check`, `run` and `table` need Python with numpy only.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p35_vulkan_decode as p35  # noqa: E402
import p36_fast_decode as p36  # noqa: E402

FLOAT = "v3c"                                                 # the float file of P34, as in P35 and P36a
TRAINED, TRAINED_RUN = "full", "r2541"                        # the trained 8-bit file of P36b
p35.FILES[TRAINED] = ("out/p36b_rock035_q8_full", "out/p36b_data/full")
F_DATA, T_DATA, A_DATA = p35.FILES[FLOAT][1], p35.FILES[TRAINED][1], "out/p36_data/" + FLOAT
D, SPV = "out/p36d_data", "out/p36d_spv"
FRAMES = int(os.environ.get("FRAMES", "100"))
ROUNDS = ("e", "f")
LIMITS = {"psnr": 50.0, "level0_same": 0.01}
P36A = {"half": 3.95, "cvi8": 0.58, "rtxntc": 0.30}           # the figures of P36a, for the session-to-session line

# way -> the file, the shader mode (None: the plain shader of P35), the precision argument of vk_bench, the weight
#        file, the layout file, the reference, and whether it needs cooperative vectors
WAYS = {
    "half": {"file": FLOAT, "mode": None, "real": "half", "weights": None, "layout": None, "ref": F_DATA + "/py_chain.u8", "coop": False},
    "float": {"file": FLOAT, "mode": None, "real": "float", "weights": None, "layout": None, "ref": F_DATA + "/py_chain.u8", "coop": False},
    "cvi8": {"file": FLOAT, "mode": 3, "real": "float", "weights": A_DATA + "/i8_src.bin", "layout": A_DATA + "/cvi8_layout.txt",
             "ref": A_DATA + "/sim_i8_chain.u8", "coop": True},
    "cvi8t": {"file": TRAINED, "mode": 3, "real": "float", "weights": T_DATA + "/i8_src.bin", "layout": D + "/cvi8t_layout.txt",
              "ref": T_DATA + "/py_chain.u8", "coop": True},
    "i8t": {"file": TRAINED, "mode": 2, "real": "float", "weights": T_DATA + "/i8_src.bin", "layout": None,
            "ref": T_DATA + "/py_chain.u8", "coop": False},
}
TRAINED_WAYS = ("cvi8t", "i8t")


def dims_of(label, far):
    m = p35.meta_of(label)
    return [m["in_dim"]] + list(m["hidden_far"] if far else m["hidden"]) + [8]


def blocks_of(label):
    """The byte offsets of each layer's parts in an i8_src.bin (near then far), and the size of the file."""
    at, blocks = 0, []
    for far in (False, True):
        parts, d = [], dims_of(label, far)
        for ni, no in zip(d[:-1], d[1:]):
            parts.append({"w": at, "b": at + no * ni, "s": at + no * ni + 4 * no})
            at += 4 * p36.i8_block_words(ni, no)
        blocks.append(parts)
    return blocks, at


def export():
    """The layout file of the trained file, the original level 0 and the level 0 PSNR of the record. The weights and
    the PyTorch decode of the trained file are those of the check of P36b (out/p36b_data/full)."""
    sys.path.insert(0, ".")
    sys.path.insert(0, "scripts")
    import p36b_q8_train as p36b
    os.makedirs(D, exist_ok=True)
    header = json.load(open(os.path.join(p35.FILES[TRAINED][0], "header.json")))
    assert not header["cfg"]["q8"].get("whole"), "a zero point is not timed here"
    assert all(dims_of(TRAINED, far) == dims_of(FLOAT, far) for far in (False, True)), "the two files do not have the same layers"
    blocks, size = blocks_of(TRAINED)
    assert size == os.path.getsize(T_DATA + "/i8_src.bin") == os.path.getsize(A_DATA + "/i8_src.bin")
    open(D + "/cvi8t_layout.txt", "w").write(p36.layout_lines(blocks, "i8"))
    original = p36b.level0_of(p36b.MATERIAL, p36b.SIZE)
    original.tofile(D + "/original_level0.u8")
    rec = [json.loads(line) for line in open("results/runs.jsonl") if '"%s"' % TRAINED_RUN in line]
    rec = [r for r in rec if r.get("run_id") == TRAINED_RUN][0]
    assert rec["name"] == "p36b_rock035_q8_full"
    info = {"trained_run": TRAINED_RUN, "trained_folder": p35.FILES[TRAINED][0], "level0_record": rec["mips"][0]["psnr_all"],
            "level0_pytorch": p36.psnr(np.fromfile(T_DATA + "/py_chain.u8", np.uint8)[:original.size], original),
            "level0_float_file": p36.psnr(np.fromfile(F_DATA + "/py_chain.u8", np.uint8)[:original.size], original)}
    json.dump(info, open(D + "/info.json", "w"), indent=1)
    print("wrote %s: the record %s has %.3f dB at level 0, its PyTorch decode here %.3f dB, the float file %.3f dB" % (
        D, TRAINED_RUN, info["level0_record"], info["level0_pytorch"], info["level0_float_file"]))


def defines(way, k):
    w = WAYS[way]
    d = p35.defines(w["file"], "float", k)
    del d["HALF"], d["WBASE"]
    far = k >= p35.meta_of(w["file"])["far_from"]
    d.update({"FAR": int(far), "MODE": w["mode"]})
    if w["mode"] == 2:
        near = dims_of(w["file"], False)
        d["QBASE"] = sum(p36.i8_block_words(ni, no) for ni, no in zip(near[:-1], near[1:])) if far else 0
    return d


def spv_folder(way):
    return p35.spv_folder(FLOAT, way) if WAYS[way]["mode"] is None else os.path.join(SPV, way)


def build():
    import shutil
    p35.RECIPES = [FLOAT]
    p35.build()                                               # vk_bench and the plain shader, half and float
    compiler = shutil.which("glslangValidator")
    for way, w in WAYS.items():
        if w["mode"] is None:
            continue
        folder, n_levels = spv_folder(way), p35.meta_of(w["file"])["n_levels"]
        if compiler is None:                                  # the pod: the SPIR-V comes from the Mac, in the pack
            made = json.load(open(os.path.join(folder, "defines.json")))
            assert all(made[str(k)] == defines(way, k) and os.path.exists(os.path.join(folder, "level_%d.spv" % k))
                       for k in range(n_levels)), "the SPIR-V in %s is not of this data folder" % folder
            continue
        os.makedirs(folder, exist_ok=True)
        for k in range(n_levels):
            subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "-S", "comp", "--quiet"]
                           + ["-D%s=%d" % kv for kv in defines(way, k).items()] + [p36.SHADER, "-o", os.path.join(folder, "level_%d.spv" % k)],
                           check=True)
        json.dump({str(k): defines(way, k) for k in range(n_levels)}, open(os.path.join(folder, "defines.json"), "w"), indent=1)
    print("%s the ways of %s: %s" % ("built" if compiler else "no glslangValidator here; the packed SPIR-V is used for", p36.SHADER,
                                    " ".join(w for w in WAYS if WAYS[w]["mode"] is not None)), flush=True)


def ways_here():
    asked = os.environ.get("WAYS")
    if asked:
        return asked.split()
    coop = p36.gpu_has_coop()
    return [w for w in WAYS if coop or not WAYS[w]["coop"]]


def bench(way, levels, frames):
    """One run of vk_bench. Returns its timing line and the comparison with the reference of this way."""
    w = WAYS[way]
    m = p35.meta_of(w["file"])
    data = p35.FILES[w["file"]][1]
    out = os.path.join(D, "vk_%s_%d.u8" % (way, levels))
    cmd = [p35.BINARY, data, spv_folder(way), w["real"], str(m["size"]), str(levels), str(frames), out]
    cmd += ([w["weights"]] if w["weights"] else []) + ([w["layout"]] if w["layout"] else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=p35.vk_env())
    if r.returncode != 0:
        raise RuntimeError("vk_bench %s: %s" % (way, (r.stderr or r.stdout).strip()))
    t = json.loads(r.stdout.strip().splitlines()[-1])
    got = np.fromfile(out, np.uint8)
    os.remove(out)
    ref = np.fromfile(w["ref"], np.uint8)[:got.size]
    diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
    original = np.fromfile(D + "/original_level0.u8", np.uint8)
    c = {"reference": w["ref"], "values": int(diff.size), "psnr": p36.psnr(got, ref), "share_equal": float((diff == 0).mean()),
         "share_within_1": float((diff <= 1).mean()), "max_diff": int(diff.max()),
         "level0_psnr": p36.psnr(got[:original.size], original)}
    if way == "float":
        c["passed"] = c["max_diff"] <= 1
    elif way == "half":
        c["passed"] = None
    else:
        c["passed"] = c["psnr"] >= LIMITS["psnr"]
        if way in TRAINED_WAYS:
            record = json.load(open(D + "/info.json"))["level0_record"]
            c["level0_record"] = record
            c["passed"] = bool(c["passed"] and abs(c["level0_psnr"] - record) <= LIMITS["level0_same"])
    return t, c


def check():
    print(subprocess.run([p35.BINARY, "caps"], capture_output=True, text=True, env=p35.vk_env()).stdout, flush=True)
    for way in ways_here():
        try:
            t, c = bench(way, p35.meta_of(WAYS[way]["file"])["n_levels"], 3)
        except RuntimeError as e:
            print("%-6s DID NOT RUN: %s" % (way, e), flush=True)
            continue
        print("%-6s chain %8.3f ms  against %-34s %6.2f dB, %.4f%% equal, largest difference %d, level 0 against the original %.3f dB%s: %s" % (
            way, t["median_ms"], c["reference"], c["psnr"], 100 * c["share_equal"], c["max_diff"], c["level0_psnr"],
            " (the record: %.3f)" % c["level0_record"] if "level0_record" in c else "", p36.check_word(c)), flush=True)


def ours_round(tag):
    for way in ways_here():
        w = WAYS[way]
        m = p35.meta_of(w["file"])
        for levels in (m["n_levels"], 1):
            try:
                t, c = bench(way, levels, FRAMES)
            except RuntimeError as e:
                print("DID NOT RUN %s: %s" % (way, e), flush=True)
                continue
            rec = {"method": "ours", "name": "p36d_vk_%s_%s_%s" % ("chain" if levels > 1 else "level0", way, tag),
                   "recipe": "v3c" if w["file"] == FLOAT else "v3c, trained with 8-bit arithmetic (P36b full)", "real": way, "way": way,
                   "order": tag, "levels": levels, "texels": t["texels"], "frames": FRAMES,
                   "gpu_ms": t["median_ms"], "gpu_ms_min": t["min_ms"], "gpu_ms_max": t["max_ms"],
                   "ns_per_texel": t["median_ms"] * 1e6 / t["texels"], "device": "Vulkan compute shader, " + t["device"],
                   "driver_version": t["driver_version"], "api_version": t["api_version"], "material": m["material"],
                   "model_folder": m["model_folder"], "shader": p35.SHADER if w["mode"] is None else p36.SHADER,
                   "check_reference": c["reference"], "check_passed": c["passed"], "psnr_to_reference": c["psnr"],
                   "share_equal_to_reference": c["share_equal"], "share_within_1_of_reference": c["share_within_1"],
                   "max_diff_to_reference": c["max_diff"], "level0_psnr_to_original": c["level0_psnr"]}
            print("%s %-26s %8.3f ms (least %.3f)  %.3f ns per texel  %6.2f dB against its reference, level 0 %.3f dB: %s" % (
                p35.log(rec), rec["name"], rec["gpu_ms"], rec["gpu_ms_min"], rec["ns_per_texel"], c["psnr"], c["level0_psnr"],
                p36.check_word(c)), flush=True)


def run():
    p35.NAME, p35.NTC_RATES, p35.FRAMES = "p36d", (3.75,), FRAMES
    print("round e: codec A, then RTXNTC", flush=True)
    ours_round("e")
    p35.rtxntc_round("e")
    print("round f: RTXNTC, then codec A", flush=True)
    p35.rtxntc_round("f")
    ours_round("f")


def table():
    recs = [json.loads(line) for line in open(p35.LOG) if line.strip()]
    recs = [r for r in recs if r["name"].startswith("p36d_") and r["order"] in ROUNDS]
    rows = {}
    for r in recs:
        rows.setdefault((r["method"], r["way"], r["levels"]), {})[r["order"]] = r
    print("%-7s %-8s %-7s %9s %9s %9s %10s  %s" % ("method", "way", "work", "order e", "order f", "mean ms", "ns/texel", "check"))
    means = {}
    for key in sorted(rows, key=lambda k: (-k[2], k[0], k[1])):
        ef = rows[key]
        work = "chain" if key[2] > 1 else "level 0"
        if "e" not in ef or "f" not in ef:
            print("%-7s %-8s %-7s  not in both rounds: no time is reported" % (key[0], key[1], work))
            continue
        if any(r.get("check_passed") is False for r in ef.values()):
            print("%-7s %-8s %-7s  the check failed: no time is reported" % (key[0], key[1], work))
            continue
        mean = (ef["e"]["gpu_ms"] + ef["f"]["gpu_ms"]) / 2
        means[key] = mean
        if key[0] == "ours":
            word = "%.2f dB against its reference, level 0 %.3f dB" % (min(r["psnr_to_reference"] for r in ef.values()), ef["e"]["level0_psnr_to_original"])
        else:
            word = "level 0 %.2f dB against the input" % ef["e"]["psnr_level0_all"] if ef["e"].get("psnr_level0_all") else "not scored"
        print("%-7s %-8s %-7s %9.3f %9.3f %9.3f %10.3f  %s" % (key[0], key[1], work, ef["e"]["gpu_ms"], ef["f"]["gpu_ms"], mean,
                                                             mean * 1e6 / ef["e"]["texels"], word))

    def word_of(ratio):
        return "codec A is faster" if ratio < 0.9 else "level" if ratio <= 1.1 else "codec A is slower"

    for levels, work in ((12, "the whole chain"), (1, "level 0 alone")):
        ours = {k[1]: v for k, v in means.items() if k[0] == "ours" and k[2] == levels}
        theirs = {k[1]: v for k, v in means.items() if k[0] == "rtxntc" and k[2] == levels}
        mark = "   <- the rule" if levels == 12 else ""
        print("\n%s" % work)
        if "cvi8t" not in ours:
            print("cvi8t has no time: R1 and R2 have no figure%s" % mark)
        if "cvi8t" in ours and theirs:
            best = min(theirs, key=theirs.get)
            ratio = ours["cvi8t"] / theirs[best]
            print("R1: the trained file, cvi8t %.3f ms; RTXNTC's fastest way (%s) %.3f ms; ratio %.2f: %s%s" % (
                ours["cvi8t"], best, theirs[best], ratio, word_of(ratio), mark))
        if "cvi8t" in ours and "cvi8" in ours:
            ratio = ours["cvi8t"] / ours["cvi8"]
            print("R2: cvi8t %.3f ms against cvi8 (not trained) %.3f ms, ratio %.2f: %s%s" % (
                ours["cvi8t"], ours["cvi8"], ratio, "training does not change the speed" if 0.9 <= ratio <= 1.1
                else "training changes the speed; the trained figure counts", mark))
        if "cvi8t" in ours and "half" in ours:
            print("the plain shader with the float file (half) %.3f ms: %.1f times the time of cvi8t" % (ours["half"], ours["half"] / ours["cvi8t"]))
        if "i8t" in ours and "int8" in theirs:
            print("without matrix hardware: the trained file i8t %.3f ms, RTXNTC without CoopVec %.3f ms, ratio %.2f" % (
                ours["i8t"], theirs["int8"], ours["i8t"] / theirs["int8"]))
        if levels == 12:
            session = [("half", ours.get("half")), ("cvi8", ours.get("cvi8")), ("rtxntc", min(theirs.values()) if theirs else None)]
            print("this session against P36a: " + ", ".join("%s %.3f ms (P36a %.2f)" % (n, v, P36A[n]) for n, v in session if v is not None))
    if os.path.exists(D + "/info.json"):
        info = json.load(open(D + "/info.json"))
        print("\nlevel 0 against the original, from the records: the float file %.2f dB, the trained 8-bit file (%s) %.2f dB" % (
            info["level0_float_file"], info["trained_run"], info["level0_record"]))


def pack():
    """Everything the pod needs, in one file. No PyTorch, no shader compiler and no RTXNTC compression on the pod."""
    ntc = p35.ntc_file(3.75)
    names = [p35.SOURCE, p35.SHADER, p36.SHADER, "experiments/p35_vulkan_decode.py", "experiments/p36_fast_decode.py",
             "experiments/p36d_trained_decode.py", "scripts/pod_p36d.sh", p35.LOG,
             os.path.join(p35.NTC_WORK, "inputs"), ntc, "out/pod_20261206/ntc_cli_linux.tgz", "out/pod_20261206/root/nvidia_icd_egl.json"]
    names += [spv_folder(way) for way in WAYS]                # the SPIR-V that was compiled on the Mac
    for data in (F_DATA, T_DATA):
        names += [os.path.join(data, f) for f in sorted(os.listdir(data))
                  if f.startswith("latents") or f in ("near.f16", "near.f32", "far.f16", "far.f32", "meta.json", "py_chain.u8", "i8_src.bin")]
    names += [os.path.join(A_DATA, f) for f in ("i8_src.bin", "cvi8_layout.txt", "sim_i8_chain.u8")]
    names += [os.path.join(D, f) for f in ("cvi8t_layout.txt", "original_level0.u8", "info.json")]
    subprocess.run(["tar", "czf", "out/p36d_pack.tgz"] + names, check=True, env={**os.environ, "COPYFILE_DISABLE": "1"})
    print("wrote out/p36d_pack.tgz: %.1f MB" % (os.path.getsize("out/p36d_pack.tgz") / 2 ** 20))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"export": export, "build": build, "check": check, "pack": pack, "run": run, "table": table}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
