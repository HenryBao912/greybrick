"""P35: the decode time of codec A against RTXNTC on the same NVIDIA GPU, with codec A as a Vulkan compute shader.

Why: the quality comparison with RTXNTC is done (three clean tests). The decode time is not. The only numbers so far are
RTXNTC's "CUDA decompression time" (2.9 ms for a 2048 chain on an RTX 4080, 2.1 ms on an RTX 4090) and codec A in
PyTorch on the RTX 4080 (106 ms, P33), which is not a shader and is only an upper limit.

What is compared, written on 13 Dec 2026 before the shader ran on any NVIDIA GPU:
  The work   "Decode on load": every texel of every mip level of one 2048x2048 material (12 levels, 5,592,405 texels,
             8 channels) is decoded one time into RGBA8 textures. One compute pass per level.
  RTXNTC     its own tool and its own shaders: `ntc-cli --vk --decompress --saveMips --benchmark 100`. The tool puts a GPU
             timer query around its compute passes and prints the median of the 100 passes (tools/cli/GraphicsPasses.cpp,
             DecompressTextureSetWithGraphicsAPI, RTXNTC v0.10.1). Two ways: with CoopVec (the FP8 weights) and with
             --no-coopVec (the INT8 weights). Dithering off (--no-dithering: plain rounding, as codec A rounds).
  Codec A    shader/vk_decode.comp run by shader/vk_bench.cpp: the same passes, two GPU timestamps written the same way
             (bottom of pipe, before the first pass and after the last), the median of 100 passes after 10 warm-up passes.
             Two ways: half precision and float.
  Material   Rock035 (a development material; the decode time does not depend on the picture). Codec A: the trained
             files of P22 and P34 (v2, v3c, v3sc). RTXNTC: compressed on the pod with the settings of
             scripts/rtxntc_compare.py at --bitsPerPixel 3.75 (the shape nearest codec A's memory) and 5.0.
  Session    One GPU, one pod, one session. Two rounds: codec A then RTXNTC, then RTXNTC then codec A. The figure of a
             row is the mean of its two medians. The least time of codec A's passes is recorded too; ntc-cli prints only
             its median.
  Also       the same for level 0 alone (4,194,304 texels): ntc-cli without --saveMips, vk_bench with LEVELS = 1.

THE RULE. Primary figure: the whole chain; codec A v3c, the faster of half and float; RTXNTC at 3.75, the faster of
CoopVec and INT8. Ratio = codec A / RTXNTC. Below 0.9: codec A is faster. 0.9 to 1.1: level. Above 1.1: codec A is
slower, by that ratio. Every other row is reported next to it, whatever it shows. Times are also given in ns per texel.

THE CHECK. Codec A: every level the shader wrote is compared with the PyTorch decode of the same file. In float, every
value must be within 1 step of 255 (as in P30 and P34 in Metal). In half, the share within 1 step is reported.
If a check fails, no time of that row is reported as a result. RTXNTC: the level-0 images that ntc-cli saves in the
benchmark run are scored against the input (PSNR), to see that the timed run decoded the picture.

WHAT I EXPECT (a guess, written before the run): codec A is slower than RTXNTC, by 1.5 to 4 times on the chain.
Reasons: in Metal on the M5 Pro, v3c takes 2.7 ns per texel at level 0; an RTX 4090 has about 8 times the arithmetic
rate, which gives 0.3 to 0.5 ns per texel, 2 to 3 ms for the chain. RTXNTC's CUDA number on the RTX 4090 is 2.1 ms, and
its Vulkan path with CoopVec is made by NVIDIA for this hardware. NVIDIA GPUs do not run half floats faster than
floats, so half will not help as it does on Apple GPUs. The shader here is a straight port of the Metal one, not tuned
for NVIDIA. No shader setting changes after the first timed run to make a line hold.

What this is not: a comparison at the same quality or with a texel cache. It is one decode of every texel, the work of
"decode on load" and of filling a cache. RTXNTC's other modes (inference on sample, on feedback) are not timed.

Usage, from the repo root:
  p35_vulkan_decode.py export     (Mac, needs PyTorch) the PyTorch decode of every level: <data>/py_chain.u8
  p35_vulkan_decode.py build      compile shader/vk_bench.cpp and the SPIR-V of every recipe, precision and level
  p35_vulkan_decode.py check      run each recipe a few passes and compare with PyTorch; nothing is recorded
  p35_vulkan_decode.py pack       (Mac) out/p35_pack.tgz: all that the pod needs (see scripts/pod_p35.sh)
  p35_vulkan_decode.py rtxntc     (pod) compress Rock035 with ntc-cli at the two rates
  p35_vulkan_decode.py run        (pod) the two rounds; records go to results/vk_decode_runs.jsonl (ids k0001...)
  p35_vulkan_decode.py table      the table from the records
Env: RECIPES (default "v2 v3c v3sc"), FRAMES (100), NTC_CLI (path of ntc-cli), NOLOG=1 (no record).
`build`, `check`, `rtxntc`, `run` and `table` need Python with numpy only (Pillow for the RTXNTC score, if it is there).
"""
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

# recipe -> (model folder, data folder of scripts/v2_shader_bench.py export). All are Rock035, seed 0, trained on the Mac.
FILES = {"v2": ("out/p22_rock035_v2", "out/p30_data/v2"),
         "v3c": ("out/p34_rock035_v3c", "out/p34_data/v3c"),
         "v3sc": ("out/p34_rock035_v3sc", "out/p34_data/v3sc"),
         "v3": ("out/p30_rock035_v3", "out/p30_data/v3"),
         "v3s": ("out/p30_rock035_v3s", "out/p30_data/v3s")}
RECIPES = os.environ.get("RECIPES", "v2 v3c v3sc").split()
REALS = ("half", "float")
FRAMES = int(os.environ.get("FRAMES", "100"))
BINARY, SOURCE, SHADER, SPV = "out/vk_bench", "shader/vk_bench.cpp", "shader/vk_decode.comp", "out/p35_spv"
LOG = "results/vk_decode_runs.jsonl"
NTC_WORK = "out/p35_rtxntc"                        # manifest and PNG levels of Rock035 (made on the Mac), .ntc files (pod)
NTC_RATES = (3.75, 5.0)
NTC_WAYS = {"coopvec": [], "int8": ["--no-coopVec"]}
NAME = "p35"                                       # the first part of a record name (P36 runs the RTXNTC rounds again)


def meta_of(recipe):
    return json.load(open(os.path.join(FILES[recipe][1], "meta.json")))


def defines(recipe, real, k):
    """Every constant of shader/vk_decode.comp for one file, one precision and one mip level (see the shader's header)."""
    data = FILES[recipe][1]
    meta = meta_of(recipe)
    j = k >> 1
    far = k >= meta["far_from"]
    hidden = meta["hidden_far"] if far else meta["hidden"]
    near_count = os.path.getsize(os.path.join(data, "near.f32")) // 4
    d = {"HALF": int(real == "half"), "LVL": k, "SIZE": meta["size"] >> k, "IN": meta["in_dim"], "LAT": meta["latent_inputs"],
         "NL": len(meta["layers"]), "DA": hidden[0], "DB": hidden[1], "DC": hidden[2] if len(hidden) > 2 else 0,
         "WBASE": near_count if far else 0}
    assert meta["in_dim"] % 4 == 0 and near_count % 4 == 0
    first_base = rest_base = 0                       # vk_bench puts layer 1's grids after layer 0's in each buffer
    for i, layer in enumerate(meta["layers"]):
        q = (1 << layer["shift"]) if k & 1 else (1 << (layer["shift"] + 1))
        if j >= layer.get("fine", 99):
            q >>= 1
        assert q >= 1
        d.update({"L%d_CH" % i: layer["ch"], "L%d_B" % i: layer["bits"] if j == 0 else layer["low"],
                  "L%d_BLEND" % i: layer["blend"], "L%d_AT" % i: layer["at"], "L%d_Q" % i: q, "L%d_GW" % i: layer["gsize"][j],
                  "L%d_FIRST" % i: int(j == 0), "L%d_OFF" % i: first_base if j == 0 else rest_base + layer["goff"][j]})
        first_base += os.path.getsize(os.path.join(data, "latents%d_first.r16" % i)) // 2
        rest_base += os.path.getsize(os.path.join(data, "latents%d_rest.r32" % i)) // 4
    return d


def spv_folder(recipe, real):
    return os.path.join(SPV, "%s_%s" % (recipe, real))


def build():
    os.makedirs("out", exist_ok=True)
    if not os.path.exists(BINARY) or os.path.getmtime(BINARY) < os.path.getmtime(SOURCE):
        mac = ["-I/opt/homebrew/include", "-L/opt/homebrew/lib", "-Wl,-rpath,/opt/homebrew/lib"] if sys.platform == "darwin" else []
        subprocess.run(["c++", "-O2", "-std=c++17", SOURCE, "-o", BINARY] + mac + ["-lvulkan"], check=True)
    import shutil
    compiler = shutil.which("glslangValidator")
    for recipe in RECIPES:
        n_levels = meta_of(recipe)["n_levels"]
        for real in REALS:
            folder = spv_folder(recipe, real)
            if compiler is None:                             # the pod: the SPIR-V files come from the Mac, in the pack
                made = json.load(open(os.path.join(folder, "defines.json")))
                assert all(made[str(k)] == defines(recipe, real, k) and os.path.exists(os.path.join(folder, "level_%d.spv" % k))
                           for k in range(n_levels)), "the SPIR-V in %s is not of this data folder" % folder
                continue
            os.makedirs(folder, exist_ok=True)
            for k in range(n_levels):
                d = defines(recipe, real, k)
                subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.2", "-S", "comp", "--quiet"]
                               + ["-D%s=%d" % kv for kv in d.items()] + [SHADER, "-o", os.path.join(folder, "level_%d.spv" % k)],
                               check=True)
            json.dump({str(k): defines(recipe, real, k) for k in range(n_levels)}, open(os.path.join(folder, "defines.json"), "w"), indent=1)
        print("%s %s: %d levels, half and float" % ("built" if compiler else "no glslangValidator here; the packed SPIR-V is used for", recipe, n_levels), flush=True)


def export():
    """The PyTorch decode of every level, from the model files (the same decode as py_full0.u8 of the Metal check)."""
    sys.path.insert(0, ".")
    sys.path.insert(0, "scripts")
    from v2_shader_bench import load
    for recipe in RECIPES:
        model_folder, data = FILES[recipe]
        path = os.path.join(data, "py_chain.u8")
        if os.path.exists(path):
            print("skip %s: %s is there" % (recipe, path))
            continue
        model = load(model_folder)
        chain = [np.asarray(model.decode_level(k), np.uint8) for k in range(model.n_levels)]
        full0 = np.fromfile(os.path.join(data, "py_full0.u8"), np.uint8)
        assert np.array_equal(chain[0].ravel(), full0), "level 0 is not the decode that the Metal check used"
        np.concatenate([c.ravel() for c in chain]).tofile(path)
        print("wrote %s: %d levels, %d bytes" % (path, len(chain), os.path.getsize(path)))


def vk_env():
    env = dict(os.environ)
    if sys.platform == "darwin":
        env.setdefault("VK_ICD_FILENAMES", "/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json")
    return env


def run_ours(recipe, real, levels, frames):
    """One run of vk_bench. Returns its timing line and the check against PyTorch, level by level."""
    meta = meta_of(recipe)
    data = FILES[recipe][1]
    out = os.path.join(data, "vk_%s_%d.u8" % (real, levels))
    r = subprocess.run([BINARY, data, spv_folder(recipe, real), real, str(meta["size"]), str(levels), str(frames), out],
                       capture_output=True, text=True, env=vk_env())
    if r.returncode != 0:
        raise RuntimeError("vk_bench %s %s: %s" % (recipe, real, (r.stderr or r.stdout).strip()))
    t = json.loads(r.stdout.strip().splitlines()[-1])
    got = np.fromfile(out, np.uint8)
    ref = np.fromfile(os.path.join(data, "py_chain.u8"), np.uint8)[:got.size]
    os.remove(out)
    diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
    rows, at = [], 0
    for k in range(levels):
        n = (meta["size"] >> k) ** 2 * 8
        part = diff[at:at + n]
        rows.append({"level": k, "values": n, "differ": int((part > 0).sum()), "over_1": int((part > 1).sum()), "max": int(part.max())})
        at += n
    check = {"values": int(diff.size), "share_equal": float((diff == 0).mean()), "share_within_1": float((diff <= 1).mean()),
             "max_diff": int(diff.max()), "levels": rows}
    return t, check


def check():
    for recipe in RECIPES:
        for real in REALS:
            t, c = run_ours(recipe, real, meta_of(recipe)["n_levels"], 3)
            worst = max(c["levels"], key=lambda r: r["max"])
            print("%-5s %-5s %s  chain %8.3f ms  %.4f%% equal, %.6f%% within 1 step, largest difference %d (level %d); "
                  "values over 1 step by level: %s" % (recipe, real, t["device"], t["median_ms"], 100 * c["share_equal"],
                                                        100 * c["share_within_1"], c["max_diff"], worst["level"],
                                                        " ".join(str(r["over_1"]) for r in c["levels"])), flush=True)


def log(rec):
    if os.environ.get("NOLOG"):
        return "-"
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    count = sum(1 for _ in open(LOG)) if os.path.exists(LOG) else 0
    rec = {"run_id": "k%04d" % (count + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(LOG, "a", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")
    return rec["run_id"]


def ours_round(tag):
    for recipe in RECIPES:
        meta = meta_of(recipe)
        for levels in (meta["n_levels"], 1):
            for real in REALS:
                t, c = run_ours(recipe, real, levels, FRAMES)
                ok = c["max_diff"] <= 1 if real == "float" else None
                rec = {"method": "ours", "name": "p35_vk_%s_%s_%s_%s" % (recipe, "chain" if levels > 1 else "level0", real, tag),
                       "recipe": recipe, "real": real, "order": tag, "levels": levels, "texels": t["texels"], "frames": FRAMES,
                       "gpu_ms": t["median_ms"], "gpu_ms_min": t["min_ms"], "gpu_ms_max": t["max_ms"],
                       "ns_per_texel": t["median_ms"] * 1e6 / t["texels"], "device": "Vulkan compute shader, " + t["device"],
                       "driver_version": t["driver_version"], "api_version": t["api_version"], "material": meta["material"],
                       "model_folder": meta["model_folder"], "hidden": meta["hidden"], "hidden_far": meta.get("hidden_far", meta["hidden"]),
                       "mlp_madds": meta["mlp_madds"], "check_float_passed": ok, "share_equal_to_python": c["share_equal"],
                       "share_within_1_of_python": c["share_within_1"], "max_diff_to_python": c["max_diff"]}
                print("%s %-34s %8.3f ms (least %.3f)  %.3f ns per texel  within 1 step %.6f%%, largest difference %d%s" % (
                    log(rec), rec["name"], rec["gpu_ms"], rec["gpu_ms_min"], rec["ns_per_texel"], 100 * c["share_within_1"],
                    c["max_diff"], "" if ok is not False else "   CHECK FAILED"), flush=True)


def ntc_tool():
    tool = os.environ.get("NTC_CLI")
    if not tool or not os.path.exists(tool):
        raise SystemExit("set NTC_CLI to the path of ntc-cli")
    return tool


def ntc_file(rate):
    return os.path.join(NTC_WORK, "rock035_b%g_seed1.ntc" % rate)


def rtxntc_compress():
    """The .ntc files, with the settings of scripts/rtxntc_compare.py (100,000 steps, seed 1, no GDeflate)."""
    tool = ntc_tool()
    for rate in NTC_RATES:
        if os.path.exists(ntc_file(rate)):
            print("skip %s: it is there" % ntc_file(rate))
            continue
        cmd = [tool, "--loadManifest", os.path.join(NTC_WORK, "inputs", "manifest.json"), "--compress", "--bitsPerPixel", "%g" % rate,
               "--trainingSteps", "100000", "--randomSeed", "1", "--gdeflate", "none", "--decompress", "--saveCompressed", ntc_file(rate)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        open(ntc_file(rate) + ".compress.log", "w").write("> %s\n%s\n%s" % (" ".join(cmd), r.stdout, r.stderr))
        if r.returncode != 0 or not os.path.exists(ntc_file(rate)):
            raise RuntimeError("ntc-cli --compress failed at %g: see %s.compress.log" % (rate, ntc_file(rate)))
        cuda = re.findall(r"CUDA decompression time: ([0-9.]+) ms", r.stdout)
        print("wrote %s in %.0f s, %d bytes; CUDA decompression time printed: %s ms" % (
            ntc_file(rate), time.time() - t0, os.path.getsize(ntc_file(rate)), ", ".join(cuda) or "none"), flush=True)


def score_rtxntc(folder):
    """PSNR of the level-0 images ntc-cli saved against the input images, all 8 channels. None without Pillow."""
    try:
        from PIL import Image
    except ImportError:
        return None
    se, n = 0.0, 0
    for name, channels in (("color", 3), ("normal", 3), ("roughness", 1), ("ao", 1)):
        got = np.asarray(Image.open(os.path.join(folder, name + ".png")).convert("RGB"), np.float64)[..., :channels]
        ref = np.asarray(Image.open(os.path.join(NTC_WORK, "inputs", "%s_00.png" % name)).convert("RGB"), np.float64)[..., :channels]
        se += ((got - ref) ** 2).sum()
        n += got.size
    return float(10 * np.log10(255.0 ** 2 / (se / n)))


def rtxntc_round(tag):
    tool = ntc_tool()
    for rate in NTC_RATES:
        for levels in (12, 1):
            for way, extra in NTC_WAYS.items():
                folder = os.path.join(NTC_WORK, "decoded_%g_%s_%d_%s" % (rate, way, levels, tag))
                cmd = [tool, "--vk", "--loadCompressed", ntc_file(rate), "--decompress", "--saveImages", folder, "--imageFormat", "png",
                       "--bcFormat", "none", "--no-dithering", "--benchmark", str(FRAMES)] + (["--saveMips"] if levels > 1 else []) + extra
                r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
                out = (r.stdout or "") + (r.stderr or "")
                name = "%s_rtxntc_b%g_%s_%s_%s" % (NAME, rate, "chain" if levels > 1 else "level0", way, tag)
                open(os.path.join(NTC_WORK, name + ".log"), "w").write("> %s\n%s" % (" ".join(cmd), out))
                ms = re.search(r"Median decompression time over (\d+) iterations: ([0-9.]+) ms", out)
                using = re.search(r"Using (.+) with (\w+) API\. CoopVec \[(\w)\]", out)
                if r.returncode != 0 or not ms or not using:
                    print("FAILED %s: see %s" % (name, os.path.join(NTC_WORK, name + ".log")), flush=True)
                    continue
                if (using.group(3) == "Y") != (way == "coopvec"):
                    print("FAILED %s: the tool printed CoopVec [%s]" % (name, using.group(3)), flush=True)
                    continue
                texels = sum((2048 >> k) ** 2 for k in range(levels))
                rec = {"method": "rtxntc", "name": name, "rate_asked": rate, "weights": "FP8, CoopVec" if way == "coopvec" else "INT8, no CoopVec",
                       "way": way, "order": tag, "levels": levels, "texels": texels, "frames": int(ms.group(1)), "gpu_ms": float(ms.group(2)),
                       "ns_per_texel": float(ms.group(2)) * 1e6 / texels, "device": "ntc-cli, %s, %s" % (using.group(2), using.group(1)),
                       "file_bytes": os.path.getsize(ntc_file(rate)), "material": "acg_rock035", "psnr_level0_all": score_rtxntc(folder),
                       "command": " ".join(cmd[1:])}
                print("%s %-34s %8.3f ms  %.3f ns per texel  level 0 PSNR %s" % (
                    log(rec), name, rec["gpu_ms"], rec["ns_per_texel"],
                    "%.2f dB" % rec["psnr_level0_all"] if rec["psnr_level0_all"] else "not scored"), flush=True)


def run():
    print("round a: codec A, then RTXNTC", flush=True)
    ours_round("a")
    rtxntc_round("a")
    print("round b: RTXNTC, then codec A", flush=True)
    rtxntc_round("b")
    ours_round("b")


def table():
    recs = [json.loads(line) for line in open(LOG) if line.strip()]
    rows = {}
    for r in recs:
        key = (r["method"], r.get("recipe") or "b%g" % r["rate_asked"], r.get("real") or r["way"], r["levels"])
        rows.setdefault(key, {})[r["order"]] = r
    print("%-7s %-6s %-8s %-7s %9s %9s %9s %10s %9s" % ("method", "file", "way", "work", "order a", "order b", "mean ms", "ns/texel", "least ms"))
    means = {}
    for key in sorted(rows, key=lambda k: (-k[3], k[0], k[1], k[2])):
        ab = rows[key]
        if "a" not in ab or "b" not in ab:
            continue
        if any(r.get("check_float_passed") is False for r in ab.values()):
            print("%-7s %-6s %-8s %-7s  the check against PyTorch failed: no time is reported" % (key[0], key[1], key[2], "chain" if key[3] > 1 else "level 0"))
            continue
        mean = (ab["a"]["gpu_ms"] + ab["b"]["gpu_ms"]) / 2
        means[key] = mean
        least = min(r.get("gpu_ms_min", float("nan")) for r in ab.values())
        print("%-7s %-6s %-8s %-7s %9.3f %9.3f %9.3f %10.3f %9s" % (
            key[0], key[1], key[2], "chain" if key[3] > 1 else "level 0", ab["a"]["gpu_ms"], ab["b"]["gpu_ms"], mean,
            mean * 1e6 / ab["a"]["texels"], "%.3f" % least if least == least else "-"))
    for levels, word in ((12, "the whole chain"), (1, "level 0 alone")):
        ours = {k[2]: v for k, v in means.items() if k[0] == "ours" and k[1] == "v3c" and k[3] == levels}
        theirs = {k[2]: v for k, v in means.items() if k[0] == "rtxntc" and k[1] == "b3.75" and k[3] == levels}
        if ours and theirs:
            a, b = min(ours, key=ours.get), min(theirs, key=theirs.get)
            ratio = ours[a] / theirs[b]
            word2 = "codec A is faster" if ratio < 0.9 else "level" if ratio <= 1.1 else "codec A is slower"
            print("%s: codec A v3c (%s) %.3f ms, RTXNTC at 3.75 (%s) %.3f ms, ratio %.2f: %s%s" % (
                word, a, ours[a], b, theirs[b], ratio, word2, "   <- the primary figure of the rule" if levels == 12 else ""))


def pack():
    """Everything the pod needs, in one file. The RTXNTC inputs (PNG levels and manifest) are made here, with the code
    of scripts/rtxntc_compare.py, so that the pod needs no Pillow and no PyTorch."""
    sys.path.insert(0, "scripts")
    import rtxntc_compare as rc
    inputs = os.path.join(NTC_WORK, "inputs")
    if not os.path.exists(os.path.join(inputs, "manifest.json")):
        rc.write_inputs(rc.reference_chain("acg_rock035"), inputs)
    names = [SOURCE, SHADER, "experiments/p35_vulkan_decode.py", "scripts/pod_p35.sh", inputs,
             "out/pod_20261206/ntc_cli_linux.tgz", "out/pod_20261206/root/nvidia_icd_egl.json"]
    for recipe in RECIPES:
        data = FILES[recipe][1]
        names += [spv_folder(recipe, real) for real in REALS]    # the SPIR-V that passed the check on the Mac
        names += [os.path.join(data, f) for f in sorted(os.listdir(data))
                  if f.startswith("latents") or f in ("near.f16", "near.f32", "far.f16", "far.f32", "meta.json", "py_chain.u8")]
    subprocess.run(["tar", "czf", "out/p35_pack.tgz"] + names, check=True, env={**os.environ, "COPYFILE_DISABLE": "1"})
    print("wrote out/p35_pack.tgz: %.1f MB, recipes %s" % (os.path.getsize("out/p35_pack.tgz") / 2 ** 20, " ".join(RECIPES)))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"export": export, "build": build, "check": check, "pack": pack, "rtxntc": rtxntc_compress, "run": run, "table": table}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
