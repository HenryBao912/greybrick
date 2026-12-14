"""P36a: how fast can the decoder of codec A run on an NVIDIA GPU, if it runs the way RTXNTC's decoder runs?

Why: P35 measured codec A v3c at 3.76 ms for a 2048 chain on an RTX 4090 and RTXNTC at 0.29 ms (1.13 ms without
cooperative vectors). Both networks have 8,192 multiplies per texel. RTXNTC's source shows where its time comes from:
8-bit weights, 8-bit values between the layers, and the GPU's matrix hardware through cooperative vectors
(include/libntc/shaders/InferenceCoopVec.hlsli and Inference.hlsli, RTXNTC v0.10.1). Codec A in P35 is a plain shader
with float dot products. This experiment measures how much of the gap each of those parts is, before any training
work. It changes no file format and trains nothing.

What is timed, written on 14 Dec 2026 before any of it ran on an NVIDIA GPU. The work, the timer and the session are
those of P35 (experiments/p35_vulkan_decode.py): every texel of the 2048 chain of Rock035 decoded one time into RGBA8
textures, one compute pass per level, two GPU timestamps, the median of 100 passes after 10 warm-up passes, one RTX 4090
pod, two rounds (codec A then RTXNTC, then RTXNTC then codec A; the labels are c and d, because a and b are the rounds
of P35 in the same record file). The file is the v3c file of P34. The ways (shader/vk_decode_fast.comp):

  half, float  the P35 shader, timed again in this session
  nomlp        no network: the latents, the positions and the write to the textures only
  cv16         the network through cooperative vectors with the 16-bit float weights of the file, in the driver's
               "inferencing optimal" layout. The quality of the file. This is what could be used today.
  cv16r        the same with the matrix left row-major (no conversion by the driver)
  cv8          cooperative vectors with weights and layer inputs as 8-bit floats (E4M3), as RTXNTC's hidden layers.
               The weights are the file's weights rounded to E4M3. NOT trained for it.
  cvi8         cooperative vectors with 8-bit integer weights and 8-bit integer values between the layers. One step
               per row of a matrix, one step per layer for the values (from the largest value on a sample). NOT trained.
  i8           the same numbers as cvi8 with packed 8-bit dot products and no cooperative vectors, as RTXNTC's INT8 path
  RTXNTC       the .ntc file of P35 at 3.75 bpp (the same file, not compressed again), with CoopVec and with --no-coopVec

THE RULE. The whole chain; the figure of a way is the mean of its two medians.
  Q1, what could be used today: the fastest of half, float, cv16, cv16r (they decode the file at its quality)
      against the fastest RTXNTC way. Ratio = codec A / RTXNTC.
  Q2, the limit with 8-bit arithmetic: the fastest of cv8, cvi8, i8 against the fastest RTXNTC way.
  For both: below 0.9 codec A is faster, 0.9 to 1.1 level, above 1.1 codec A is slower by that ratio.
  Also reported, whatever they show: i8 against RTXNTC without CoopVec (the two paths without matrix hardware), nomlp
  as a share of each way, and level 0 alone.
  What follows: training v3c with 8-bit arithmetic in the loop (P36b) is worth its cost only if Q2's time is at most
  2/3 of Q1's time. If it is not, the 8-bit path is closed and cv16 is the result.

THE CHECK. Each way's output on the pod is compared with a reference that is made on the Mac before the pod starts:
  half, float  the PyTorch decode. Float: every value within 1 step of 255, as in P35. Half: reported.
  cv16, cv16r  the PyTorch decode: PSNR of the shader output against it at least 50 dB (the plain half shader has 59 dB)
  i8, cvi8     a numpy copy of the 8-bit integer scheme (sim_i8): at least 50 dB
  nomlp        a numpy copy (sim_nomlp): at least 50 dB
  cv8          a numpy copy of the E4M3 arithmetic (sim_cv8): at least 30 dB. The limit is low because the driver's
               rounding and sum inside the multiply are not specified, and one layer input that rounds the other way
               moves the outputs by several steps.
A way that fails its check has no time reported as a result. A way that does not run or fails its check on the pod can
be repaired there, and the repair is reported. A way that passed is not changed after its first timed run. The new
shader cannot be checked on the Mac for cv16, cv16r, cv8 and cvi8 (MoltenVK has no cooperative vectors); nomlp and i8
are checked on the Mac through MoltenVK. RTXNTC: the level-0 images of the timed run are scored, as in P35.

WHAT I EXPECT (guesses, written before the run; my P35 guess was wrong by a factor of 3, so the confidence is low).
Chain times on the RTX 4090: nomlp 0.15 to 0.4 ms; cv16 1.0 to 2.0 ms; cv16r not faster than cv16; cv8 0.4 to 0.8 ms;
cvi8 0.4 to 0.8 ms; i8 1.0 to 1.6 ms (RTXNTC's own INT8 path took 1.13 ms). So Q1: slower by 3.5 to 7 times. Q2: slower
by 1.4 to 2.8 times. The rest of the gap would then be the inputs: codec A reads 8 grid cells from buffers and unpacks
them by hand, RTXNTC samples a texture.
Quality of the untrained 8-bit numbers (level 0 of Rock035 against the original, the file has 32.10 dB): i8 and cvi8
29 to 31.5 dB; cv8 22 to 28 dB. These are not results about quality: nothing is trained. They are written down so that
the next step (P36b) starts from a known place.

What this is not: a new recipe, a claim about quality with 8-bit weights, or a timing of any GPU but the RTX 4090.

Usage, from the repo root:
  p36_fast_decode.py export     (Mac, needs PyTorch) the weight files, layout files and numpy references: out/p36_data/v3c
  p36_fast_decode.py build      compile shader/vk_bench.cpp and the SPIR-V of every way and level (out/p36_spv)
  p36_fast_decode.py check      run each way a few passes and compare with its reference; nothing is recorded
  p36_fast_decode.py pack       (Mac) out/p36_pack.tgz: all that the pod needs (see scripts/pod_p36.sh)
  p36_fast_decode.py run        (pod) the two rounds; records go to results/vk_decode_runs.jsonl (after those of P35)
  p36_fast_decode.py table      the table and the lines of the rule, from the records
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

RECIPE = "v3c"
DATA = p35.FILES[RECIPE][1]                            # latents, near/far weights, meta.json, py_chain.u8
P36 = "out/p36_data/" + RECIPE                         # what `export` makes
SPV = "out/p36_spv"
SHADER = "shader/vk_decode_fast.comp"
FRAMES = int(os.environ.get("FRAMES", "100"))
E4M3, SINT8, FLOAT16 = 1000491002, 3, 0                # VkComponentTypeKHR, also the values of the GLSL constants
ROUNDS = ("c", "d")

# way -> the shader constants, the precision argument of vk_bench, the weight file, the layout file, the reference,
#        the least PSNR against the reference, and whether it needs cooperative vectors.
WAYS = {
    "nomlp": {"defs": {"MODE": 0}, "real": "float", "weights": DATA + "/near.f16", "layout": None, "ref": P36 + "/sim_nomlp_chain.u8", "min_psnr": 50.0, "coop": False},
    "cv16": {"defs": {"MODE": 1, "WT": FLOAT16, "ROWMAJOR": 0}, "real": "half", "weights": P36 + "/cv16_src.bin", "layout": P36 + "/cv16_layout.txt", "ref": DATA + "/py_chain.u8", "min_psnr": 50.0, "coop": True},
    "cv16r": {"defs": {"MODE": 1, "WT": FLOAT16, "ROWMAJOR": 1}, "real": "half", "weights": P36 + "/cv16_src.bin", "layout": P36 + "/cv16r_layout.txt", "ref": DATA + "/py_chain.u8", "min_psnr": 50.0, "coop": True},
    "cv8": {"defs": {"MODE": 1, "WT": E4M3, "ROWMAJOR": 0}, "real": "half", "weights": P36 + "/cv8_src.bin", "layout": P36 + "/cv8_layout.txt", "ref": P36 + "/sim_cv8_chain.u8", "min_psnr": 30.0, "coop": True},
    "cvi8": {"defs": {"MODE": 3}, "real": "float", "weights": P36 + "/i8_src.bin", "layout": P36 + "/cvi8_layout.txt", "ref": P36 + "/sim_i8_chain.u8", "min_psnr": 50.0, "coop": True},
    "i8": {"defs": {"MODE": 2}, "real": "float", "weights": P36 + "/i8_src.bin", "layout": None, "ref": P36 + "/sim_i8_chain.u8", "min_psnr": 50.0, "coop": False},
}
PLAIN = ("half", "float")                              # the P35 shader
SAME_QUALITY = ("half", "float", "cv16", "cv16r")      # Q1
EIGHT_BIT = ("cv8", "cvi8", "i8")                      # Q2


def meta():
    return p35.meta_of(RECIPE)


def dims_of(far):
    m = meta()
    return [m["in_dim"]] + list(m["hidden_far"] if far else m["hidden"]) + [8]


def layers_f16(far):
    """The layers of one decoder from the file's 16-bit weights: [(W (NO x NI), bias (NO))], float64."""
    flat = np.fromfile(os.path.join(DATA, "far.f16" if far else "near.f16"), "<f2").astype(np.float64)
    dims, at, out = dims_of(far), 0, []
    for ni, no in zip(dims[:-1], dims[1:]):
        w = flat[at:at + no * ni].reshape(no, ni)
        b = flat[at + no * ni:at + no * ni + no]
        at += no * ni + no
        out.append((w, b))
    assert at == flat.size
    return out


# ---- E4M3: the 8-bit float of VK_COMPONENT_TYPE_FLOAT_E4M3_NV (1 sign bit, 4 exponent bits, 3 mantissa bits) --------
def e4m3_values():
    """The value of every code 0..126 (code 127 is NaN): subnormals m/8 * 2^-6, then (1 + m/8) * 2^(e-7). Largest: 448."""
    c = np.arange(127)
    e, m = c >> 3, c & 7
    return np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))


E4M3_VALUES = e4m3_values()


def e4m3_codes(a):
    """Round to the nearest E4M3 value, ties to the even code, larger values to 448. Returns uint8 codes."""
    a = np.asarray(a, np.float64)
    mag = np.minimum(np.abs(a), E4M3_VALUES[-1])
    hi = np.clip(np.searchsorted(E4M3_VALUES, mag), 1, 126)
    lo = hi - 1
    d_lo, d_hi = mag - E4M3_VALUES[lo], E4M3_VALUES[hi] - mag
    code = np.where(d_hi < d_lo, hi, np.where(d_lo < d_hi, lo, np.where(hi % 2 == 0, hi, lo)))
    return (code | np.where(np.signbit(a), 0x80, 0)).astype(np.uint8)


def e4m3_round(a):
    codes = e4m3_codes(a)
    return np.where(codes & 0x80, -1.0, 1.0) * E4M3_VALUES[codes & 0x7F]


# ---- the 8-bit integer scheme of modes 2 and 3 (see the header of shader/vk_decode_fast.comp) ----------------------
def hard_gelu32(y):
    return y * np.clip(y * np.float32(1.0 / 3.0) + np.float32(0.5), np.float32(0.0), np.float32(1.0))


def int8_layers(far, hmax):
    """[(w_q int8 (NO x NI), bias_q int32, scale float32 (NO), inv_step float32)] for one decoder. hmax: the largest
    value after each hidden layer on the sample (see calibrate)."""
    out, step_in = [], 1.0 / 127.0
    layers = layers_f16(far)
    for i, (w, b) in enumerate(layers):
        step_w = np.abs(w).max(1) / 127.0
        step_w[step_w == 0] = 1.0
        w_q = np.rint(w / step_w[:, None])
        scale = (step_w * step_in).astype(np.float32)
        b_q = np.rint(b / (step_w * step_in))
        assert np.abs(w_q).max() <= 127 and np.abs(b_q).max() < 2 ** 30
        last = i == len(layers) - 1
        inv = np.float32(0.0 if last else 127.0 / hmax[i])
        out.append((w_q.astype(np.int8), b_q.astype(np.int32), scale, inv))
        step_in = hmax[i] / 127.0 if not last else None
    return out


def sim_i8(feats, layers):
    """The decode of mode 2 and mode 3 for feats (n x IN, float32). Returns n x 8 float32."""
    q = np.clip(np.rint(feats.astype(np.float32) * np.float32(127.0)), -127, 127).astype(np.float64)
    for layer in layers:
        w_q, b_q, scale, inv = layer[:4]
        zero = np.float32(layer[4]) if len(layer) > 4 else np.float32(0.0)   # P36b: the zero point of the codes; 0 in P36a
        acc = q @ w_q.astype(np.float64).T + b_q                     # whole numbers: exact in float64
        y = acc.astype(np.float32) * scale
        if inv == 0:
            return y
        q = np.clip(np.rint(hard_gelu32(y) * inv) - zero, -127, 127).astype(np.float64)


def sim_cv8(feats, layers):
    """The decode of mode 1 with E4M3: inputs and weights as E4M3, the sum in float64, the result and the activation
    in 16-bit floats. The driver's own rounding inside the multiply is not specified; this is the nearest plain model."""
    x = e4m3_round(feats.astype(np.float16))
    for i, (w, b) in enumerate(layers):
        y = (x @ e4m3_round(w).T + b).astype(np.float16)
        if i == len(layers) - 1:
            return y.astype(np.float32)
        h = y * np.clip(y * np.float16(1.0 / 3.0) + np.float16(0.5), np.float16(0.0), np.float16(1.0))
        x = e4m3_round(h)


def sim_float_hidden(feats, layers):
    """The largest value after each hidden layer, with the file's weights in float (for the steps of the 8-bit values)."""
    x, out = feats.astype(np.float64), []
    for w, b in layers[:-1]:
        y = x @ w.T + b
        x = y * np.clip(y / 3.0 + 0.5, 0.0, 1.0)
        out.append(float(x.max()))
    return out


def sim_nomlp(feats):
    f = feats.astype(np.float32)
    n_in = f.shape[1]
    a, b = np.zeros((f.shape[0], 4), np.float32), np.zeros((f.shape[0], 4), np.float32)
    for i in range(n_in // 8):
        a += f[:, 8 * i:8 * i + 4]
        b += f[:, 8 * i + 4:8 * i + 8]
    if (n_in // 4) % 2 == 1:
        a += f[:, n_in - 4:]
    return np.concatenate([a, b], 1) * np.float32(0.25)


def store_u8(out):
    """The rounding of the shader's store(): floor(clamp(x, 0, 1) * 255 + 0.5), in float32."""
    return np.floor(np.clip(out.astype(np.float32), 0, 1) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def i8_block_words(ni, no):
    return no * (ni // 4) + 2 * no + 4


def i8_base_words(far):
    """QBASE of the shader: the far decoder is stored after the near one."""
    d = dims_of(False)
    return sum(i8_block_words(ni, no) for ni, no in zip(d[:-1], d[1:])) if far else 0


def layout_lines(far_blocks, kind):
    """The lines of a layout file. far_blocks: for near then far, the byte offset of each layer's parts."""
    lines = []
    for d, blocks in enumerate(far_blocks):
        dims = dims_of(bool(d))
        for layer, (ni, no, parts) in enumerate(zip(dims[:-1], dims[1:], blocks)):
            if kind == "i8":
                lines.append("M %d %d %d %d %d 2" % (d * 4 + layer, SINT8, no, ni, parts["w"]))
                lines.append("B %d %d %d" % (16 + d * 4 + layer, parts["b"], 4 * no))
                lines.append("B %d %d %d" % (32 + d * 4 + layer, parts["s"], 4 * no + 16))
            else:
                ctype, layout = {"cv16": (FLOAT16, 2), "cv16r": (FLOAT16, 0), "cv8": (E4M3, 2)}[kind]
                lines.append("M %d %d %d %d %d %d" % (d * 4 + layer, ctype, no, ni, parts["w"], layout))
                lines.append("B %d %d %d" % (16 + d * 4 + layer, parts["b"], 2 * no))
    return "\n".join(lines) + "\n"


def export():
    """The weight files, the layout files and the numpy references. Needs the model (PyTorch) for the inputs of the
    network: they are the same inputs that the PyTorch decode of the check uses."""
    import torch
    sys.path.insert(0, ".")
    sys.path.insert(0, "scripts")
    from v2_shader_bench import load
    os.makedirs(P36, exist_ok=True)
    m = meta()
    model = load(m["model_folder"]).eval()
    assert not model.cfg.get("out_norm") and not model.cfg.get("center"), "the shaders have no output range and no centred latents"
    n_levels, far_from, size = m["n_levels"], m["far_from"], m["size"]

    def feats_of(k, index):
        with torch.no_grad():
            s = size >> k
            i = torch.as_tensor(index, device=model.table.device)
            return model.features(i % s, torch.div(i, s, rounding_mode="floor"), torch.full_like(i, k)).cpu().numpy()

    # ---- the steps of the 8-bit values: the largest value after each hidden layer, on a sample of texels ---------
    rng = np.random.default_rng(0)
    hmax = []
    for far in (False, True):
        levels = [k for k in range(n_levels) if (k >= far_from) == far]
        sample = []
        for k in levels:
            n = (size >> k) ** 2
            sample.append(feats_of(k, np.sort(rng.choice(n, min(n, 65536), replace=False))))
        hmax.append(sim_float_hidden(np.concatenate(sample), layers_f16(far)))
    q_layers = [int8_layers(far, hmax[int(far)]) for far in (False, True)]

    # ---- the weight files and the layout files -------------------------------------------------------------------
    blob, blocks = b"", []
    for far in (False, True):
        assert len(blob) == 4 * i8_base_words(far)
        parts = []
        for w_q, b_q, scale, inv in q_layers[int(far)]:
            at = len(blob)
            block = w_q.tobytes() + b_q.astype("<i4").tobytes() + scale.astype("<f4").tobytes() + np.array([inv, 0, 0, 0], "<f4").tobytes()
            assert len(block) == 4 * i8_block_words(w_q.shape[1], w_q.shape[0])
            parts.append({"w": at, "b": at + w_q.size, "s": at + w_q.size + 4 * b_q.size})
            blob += block
        blocks.append(parts)
    open(P36 + "/i8_src.bin", "wb").write(blob)
    open(P36 + "/cvi8_layout.txt", "w").write(layout_lines(blocks, "i8"))

    for kind in ("cv16", "cv8"):
        blob, blocks = b"", []
        for far in (False, True):
            parts = []
            for w, b in layers_f16(far):
                at = len(blob)
                wb = w.astype("<f2").tobytes() if kind == "cv16" else e4m3_codes(w).tobytes()
                parts.append({"w": at, "b": at + len(wb)})
                blob += wb + b.astype("<f2").tobytes()
            blocks.append(parts)
        open(P36 + "/%s_src.bin" % kind, "wb").write(blob)
        open(P36 + "/%s_layout.txt" % kind, "w").write(layout_lines(blocks, kind))
        if kind == "cv16":
            open(P36 + "/cv16r_layout.txt", "w").write(layout_lines(blocks, "cv16r"))

    # ---- the references: every level, the numpy copy of each way -------------------------------------------------
    sims = {"i8": lambda f, far: sim_i8(f, q_layers[int(far)]), "cv8": lambda f, far: sim_cv8(f, layers_f16(far)),
            "nomlp": lambda f, far: sim_nomlp(f)}
    chains = {name: [] for name in sims}
    for k in range(n_levels):
        n = (size >> k) ** 2
        for start in range(0, n, 1 << 18):
            f = feats_of(k, np.arange(start, min(n, start + (1 << 18))))
            for name, fn in sims.items():
                chains[name].append(store_u8(fn(f, k >= far_from)))
        print("level %d done" % k, flush=True)
    py = np.fromfile(DATA + "/py_chain.u8", np.uint8)
    level0 = size * size * 8
    from ntc.data import load_material
    from ntc.mips import build_mips
    original = np.asarray(build_mips(load_material(model.cfg["material"], model.cfg.get("size"))[0])[0], np.uint8).ravel()
    quality = {"file (PyTorch decode)": psnr(py[:level0], original)}
    for name, parts in chains.items():
        chain = np.concatenate([p.ravel() for p in parts])
        assert chain.size == py.size
        chain.tofile(P36 + "/sim_%s_chain.u8" % name)
        if name != "nomlp":
            quality["%s, not trained" % name] = psnr(chain[:level0], original)
    info = {"recipe": RECIPE, "model_folder": m["model_folder"], "hmax_near": hmax[0], "hmax_far": hmax[1],
            "psnr_level0_against_original": quality, "i8_words": len(open(P36 + "/i8_src.bin", "rb").read()) // 4}
    json.dump(info, open(P36 + "/info.json", "w"), indent=1)
    print("wrote %s" % P36)
    print("largest value after each hidden layer: near %s, far %s" % (["%.2f" % h for h in hmax[0]], ["%.2f" % h for h in hmax[1]]))
    for name, value in quality.items():
        print("level 0 against the original, %-24s %.2f dB" % (name, value))


def defines(way, k):
    d = p35.defines(RECIPE, "float", k)
    del d["HALF"], d["WBASE"]
    far = k >= meta()["far_from"]
    d["FAR"] = int(far)
    d.update(WAYS[way]["defs"])
    if way == "i8":
        d["QBASE"] = i8_base_words(far)
    return d


def spv_folder(way):
    return p35.spv_folder(RECIPE, way) if way in PLAIN else os.path.join(SPV, way)


def build():
    import shutil
    p35.RECIPES = [RECIPE]
    p35.build()                                               # vk_bench and the P35 shader, half and float
    compiler = shutil.which("glslangValidator")
    n_levels = meta()["n_levels"]
    for way in WAYS:
        folder = spv_folder(way)
        if compiler is None:                                  # the pod: the SPIR-V comes from the Mac, in the pack
            made = json.load(open(os.path.join(folder, "defines.json")))
            assert all(made[str(k)] == defines(way, k) and os.path.exists(os.path.join(folder, "level_%d.spv" % k))
                       for k in range(n_levels)), "the SPIR-V in %s is not of this data folder" % folder
            continue
        os.makedirs(folder, exist_ok=True)
        for k in range(n_levels):
            subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "-S", "comp", "--quiet"]
                           + ["-D%s=%d" % kv for kv in defines(way, k).items()] + [SHADER, "-o", os.path.join(folder, "level_%d.spv" % k)],
                           check=True)
        json.dump({str(k): defines(way, k) for k in range(n_levels)}, open(os.path.join(folder, "defines.json"), "w"), indent=1)
    print("%s the ways of %s: %s" % ("built" if compiler else "no glslangValidator here; the packed SPIR-V is used for", SHADER, " ".join(WAYS)), flush=True)


def gpu_has_coop():
    r = subprocess.run([p35.BINARY, "caps"], capture_output=True, text=True, env=p35.vk_env())
    return "feature cooperativeVector: 1" in r.stdout


def ways_here():
    asked = os.environ.get("WAYS")
    if asked:
        return asked.split()
    coop = gpu_has_coop()
    return list(PLAIN) + [w for w in WAYS if coop or not WAYS[w]["coop"]]


def bench(way, levels, frames):
    """One run of vk_bench. Returns its timing line and the comparison with the reference of this way."""
    m = meta()
    plain = way in PLAIN
    real = way if plain else WAYS[way]["real"]
    ref_path = DATA + "/py_chain.u8" if plain else WAYS[way]["ref"]
    out = os.path.join(P36 if os.path.isdir(P36) else DATA, "vk_%s_%d.u8" % (way, levels))
    cmd = [p35.BINARY, DATA, spv_folder(way), real, str(m["size"]), str(levels), str(frames), out]
    if not plain:
        cmd += [WAYS[way]["weights"]] + ([WAYS[way]["layout"]] if WAYS[way]["layout"] else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=p35.vk_env())
    if r.returncode != 0:
        raise RuntimeError("vk_bench %s: %s" % (way, (r.stderr or r.stdout).strip()))
    t = json.loads(r.stdout.strip().splitlines()[-1])
    got = np.fromfile(out, np.uint8)
    ref = np.fromfile(ref_path, np.uint8)[:got.size]
    os.remove(out)
    diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
    c = {"reference": os.path.basename(ref_path), "values": int(diff.size), "psnr": psnr(got, ref), "share_equal": float((diff == 0).mean()),
         "share_within_1": float((diff <= 1).mean()), "max_diff": int(diff.max())}
    if way == "float":
        c["passed"] = c["max_diff"] <= 1
    elif way == "half":
        c["passed"] = None
    else:
        c["passed"] = c["psnr"] >= WAYS[way]["min_psnr"]
    return t, c


def check_word(c):
    return "reported" if c["passed"] is None else "passed" if c["passed"] else "CHECK FAILED"


def check():
    print(subprocess.run([p35.BINARY, "caps"], capture_output=True, text=True, env=p35.vk_env()).stdout, flush=True)
    for way in ways_here():
        try:
            t, c = bench(way, meta()["n_levels"], 3)
        except RuntimeError as e:
            print("%-6s DID NOT RUN: %s" % (way, e), flush=True)
            continue
        print("%-6s chain %8.3f ms  against %-20s %6.2f dB, %.4f%% equal, %.4f%% within 1 step, largest difference %d: %s" % (
            way, t["median_ms"], c["reference"], c["psnr"], 100 * c["share_equal"], 100 * c["share_within_1"], c["max_diff"], check_word(c)), flush=True)


def ours_round(tag):
    m = meta()
    for way in ways_here():
        for levels in (m["n_levels"], 1):
            try:
                t, c = bench(way, levels, FRAMES)
            except RuntimeError as e:
                print("DID NOT RUN %s: %s" % (way, e), flush=True)
                continue
            rec = {"method": "ours", "name": "p36_vk_%s_%s_%s_%s" % (RECIPE, "chain" if levels > 1 else "level0", way, tag),
                   "recipe": RECIPE, "real": way, "way": way, "order": tag, "levels": levels, "texels": t["texels"], "frames": FRAMES,
                   "gpu_ms": t["median_ms"], "gpu_ms_min": t["min_ms"], "gpu_ms_max": t["max_ms"],
                   "ns_per_texel": t["median_ms"] * 1e6 / t["texels"], "device": "Vulkan compute shader, " + t["device"],
                   "driver_version": t["driver_version"], "api_version": t["api_version"], "material": m["material"],
                   "model_folder": m["model_folder"], "shader": p35.SHADER if way in PLAIN else SHADER,
                   "check_reference": c["reference"], "check_passed": c["passed"], "psnr_to_reference": c["psnr"],
                   "share_equal_to_reference": c["share_equal"], "share_within_1_of_reference": c["share_within_1"],
                   "max_diff_to_reference": c["max_diff"]}
            print("%s %-30s %8.3f ms (least %.3f)  %.3f ns per texel  %6.2f dB against %s, largest difference %d: %s" % (
                p35.log(rec), rec["name"], rec["gpu_ms"], rec["gpu_ms_min"], rec["ns_per_texel"], c["psnr"], c["reference"],
                c["max_diff"], check_word(c)), flush=True)


def run():
    p35.NAME, p35.NTC_RATES, p35.FRAMES = "p36", (3.75,), FRAMES
    print("round c: codec A, then RTXNTC", flush=True)
    ours_round("c")
    p35.rtxntc_round("c")
    print("round d: RTXNTC, then codec A", flush=True)
    p35.rtxntc_round("d")
    ours_round("d")


def table():
    recs = [json.loads(line) for line in open(p35.LOG) if line.strip()]
    recs = [r for r in recs if r["name"].startswith("p36_") and r["order"] in ROUNDS]
    rows = {}
    for r in recs:
        key = (r["method"], r["way"], r["levels"])
        rows.setdefault(key, {})[r["order"]] = r
    print("%-7s %-8s %-7s %9s %9s %9s %10s %9s  %s" % ("method", "way", "work", "order c", "order d", "mean ms", "ns/texel", "least ms", "check"))
    means = {}
    for key in sorted(rows, key=lambda k: (-k[2], k[0], k[1])):
        cd = rows[key]
        work = "chain" if key[2] > 1 else "level 0"
        if "c" not in cd or "d" not in cd:
            print("%-7s %-8s %-7s  not in both rounds: no time is reported" % (key[0], key[1], work))
            continue
        if any(r.get("check_passed") is False for r in cd.values()):
            print("%-7s %-8s %-7s  the check failed: no time is reported" % (key[0], key[1], work))
            continue
        mean = (cd["c"]["gpu_ms"] + cd["d"]["gpu_ms"]) / 2
        means[key] = mean
        least = min(r.get("gpu_ms_min", float("nan")) for r in cd.values())
        if key[0] == "ours":
            word = "%.2f dB against %s" % (min(r["psnr_to_reference"] for r in cd.values()), cd["c"]["check_reference"])
        else:
            word = "level 0 %.2f dB against the input" % cd["c"]["psnr_level0_all"] if cd["c"].get("psnr_level0_all") else "not scored"
        print("%-7s %-8s %-7s %9.3f %9.3f %9.3f %10.3f %9s  %s" % (
            key[0], key[1], work, cd["c"]["gpu_ms"], cd["d"]["gpu_ms"], mean, mean * 1e6 / cd["c"]["texels"],
            "%.3f" % least if least == least else "-", word))

    def word_of(ratio):
        return "codec A is faster" if ratio < 0.9 else "level" if ratio <= 1.1 else "codec A is slower"

    for levels, work in ((12, "the whole chain"), (1, "level 0 alone")):
        ours = {k[1]: v for k, v in means.items() if k[0] == "ours" and k[2] == levels}
        theirs = {k[1]: v for k, v in means.items() if k[0] == "rtxntc" and k[2] == levels}
        if not ours or not theirs:
            continue
        best = min(theirs, key=theirs.get)
        mark = "   <- the rule" if levels == 12 else ""
        print("\n%s; RTXNTC's fastest way: %s, %.3f ms" % (work, best, theirs[best]))
        times = {}
        for label, group in (("Q1, the quality of the file", SAME_QUALITY), ("Q2, 8-bit arithmetic, not trained", EIGHT_BIT)):
            have = {w: ours[w] for w in group if w in ours}
            if not have:
                print("%s: no way of this group has a time" % label)
                continue
            w = min(have, key=have.get)
            times[label[:2]] = have[w]
            ratio = have[w] / theirs[best]
            print("%s: %s %.3f ms, ratio %.2f: %s%s" % (label, w, have[w], ratio, word_of(ratio), mark))
        if "Q1" in times and "Q2" in times:
            share = times["Q2"] / times["Q1"]
            print("Q2 / Q1 = %.2f: %s%s" % (share, "at most 2/3, so training with 8-bit arithmetic (P36b) is worth its cost" if share <= 2 / 3
                                             else "above 2/3, so the 8-bit path is closed", mark))
        if "i8" in ours and "int8" in theirs:
            print("without matrix hardware: codec A i8 %.3f ms, RTXNTC without CoopVec %.3f ms, ratio %.2f" % (ours["i8"], theirs["int8"], ours["i8"] / theirs["int8"]))
        if "nomlp" in ours:
            print("the inputs alone (nomlp) %.3f ms: %s" % (ours["nomlp"], ", ".join(
                "%.0f%% of %s" % (100 * ours["nomlp"] / ours[w], w) for w in list(PLAIN) + list(WAYS) if w in ours and w != "nomlp")))
    if os.path.exists(P36 + "/info.json"):
        print("\nlevel 0 against the original, from the numpy copies on the Mac (nothing is trained for 8 bits):")
        for name, value in json.load(open(P36 + "/info.json"))["psnr_level0_against_original"].items():
            print("  %-24s %.2f dB" % (name, value))


def pack():
    """Everything the pod needs, in one file. No PyTorch, no shader compiler and no RTXNTC compression on the pod."""
    ntc = p35.ntc_file(3.75)
    if not os.path.exists(ntc):                               # the file that the P35 pod made and timed
        import shutil
        shutil.copy("out/pod_20261213/" + ntc, ntc)
    names = [p35.SOURCE, p35.SHADER, SHADER, "experiments/p35_vulkan_decode.py", "experiments/p36_fast_decode.py", "scripts/pod_p36.sh",
             os.path.join(p35.NTC_WORK, "inputs"), ntc, "out/pod_20261206/ntc_cli_linux.tgz", "out/pod_20261206/root/nvidia_icd_egl.json"]
    names += [spv_folder(way) for way in list(PLAIN) + list(WAYS)]      # the SPIR-V that was compiled on the Mac
    names += [os.path.join(DATA, f) for f in sorted(os.listdir(DATA))
              if f.startswith("latents") or f in ("near.f16", "near.f32", "far.f16", "far.f32", "meta.json", "py_chain.u8")]
    names += [os.path.join(P36, f) for f in sorted(os.listdir(P36)) if not f.startswith("vk_")]
    subprocess.run(["tar", "czf", "out/p36_pack.tgz"] + names, check=True, env={**os.environ, "COPYFILE_DISABLE": "1"})
    print("wrote out/p36_pack.tgz: %.1f MB" % (os.path.getsize("out/p36_pack.tgz") / 2 ** 20))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"export": export, "build": build, "check": check, "pack": pack, "run": run, "table": table}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
