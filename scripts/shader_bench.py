"""P12.4: run the decoder as a Metal fragment shader (shader/decode_bench.swift), check it, time it, log it.

Usage: scripts/shader_bench.py export FOLDER    FOLDER = a two-decoder, mip-0-only folder from compress.py --two-decoders
       scripts/shader_bench.py run FOLDER [FRAMES]
export writes FOLDER/shader/: the latents as one 16-bit value per latent texel (8 channels x 2 bits), each MLP's
weights as float32, the PyTorch decode of both decoders (the reference for the check), and meta.json.
run builds the Swift program if needed, runs big and small with 1 and 4 decodes per pixel plus the ASTC baseline,
compares the shader's image with the PyTorch decode, scores it against the material, and logs one line per run.
The GPU must be idle for the times to mean anything.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import container, metrics  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.run import log_run  # noqa: E402

BINARY = "out/decode_bench"


def export(folder):
    model = container.load(folder)
    out = os.path.join(folder, "shader")
    os.makedirs(out, exist_ok=True)
    grid = model.grids[0].detach().numpy()                       # (G, G, channels), values k / 3
    assert grid.shape[2] == 8 and model.cfg["grids"][0]["bits"] == 2, "the shader packs 8 channels of 2 bits into 16 bits"
    codes = np.round(grid * 3).astype(np.uint16)
    packed = sum(codes[..., k] << (2 * k) for k in range(8)).astype("<u2")   # channel k sits in bits 2k and 2k+1
    packed.tofile(os.path.join(out, "latents.r16"))
    for name, mlp in (("big", model.mlp), ("small", model.aux)):
        flat = np.concatenate([p.detach().numpy().ravel() for p in mlp.parameters()])
        flat.astype("<f4").tofile(os.path.join(out, name + ".f32"))
        flat.astype("<f2").tofile(os.path.join(out, name + ".f16"))   # the weights are FP16 values already, so this is exact
    model.decode_image().tofile(os.path.join(out, "torch_big.u8"))
    model.use_aux = True
    model.decode_image().tofile(os.path.join(out, "torch_small.u8"))
    tag = material_tag(model.cfg["material"])
    astc_dir = "runs_cache/astc_chain_%s_%d/level0" % (tag, model.height)   # the ASTC files of the equal-memory chain
    meta = {"size": model.height, "grid": grid.shape[0], "channels": 8, "material": model.cfg["material"],
            "hidden": {"big": model.cfg["hidden"][0], "small": model.cfg["aux_hidden"][0]},
            "latent_texture_bytes": int(packed.nbytes), "source_folder": folder,
            "astc": [{"block": b, "path": os.path.abspath(os.path.join(astc_dir, "%s_%s.astc" % (t, b)))}
                     for t, b in (("color", "10x10"), ("normal", "10x10"), ("packed", "12x12"))]}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("wrote %s: latent texture %d bytes for %dx%d texels" % (out, packed.nbytes, model.height, model.width))


def bench(data, which, taps, frames, variant="naive"):
    line = subprocess.run([BINARY, data, which, str(taps), str(frames), variant], check=True, capture_output=True, text=True).stdout
    return json.loads(line.strip().splitlines()[-1])


def run(folder, frames):
    data = os.path.join(folder, "shader")
    if not os.path.exists(BINARY) or os.path.getmtime(BINARY) < os.path.getmtime("shader/decode_bench.swift"):
        subprocess.run(["swiftc", "-O", "shader/decode_bench.swift", "-o", BINARY], check=True)
    meta = json.load(open(os.path.join(data, "meta.json")))
    size = meta["size"]
    ref = load_material(meta["material"], None)[0]
    madds = {"big": (4 * 8 + 12) * 64 + 64 * 64 + 64 * 8, "small": (4 * 8 + 12) * meta["hidden"]["small"]
             + meta["hidden"]["small"] ** 2 + meta["hidden"]["small"] * 8}
    jobs = [(w, t, v) for v in ("naive", "vec", "half") for w, t in (("big", 1), ("small", 1), ("big", 4), ("small", 4))]
    for which, taps, variant in jobs + [("astc", 1, "hardware")]:
        t = bench(data, which, taps, frames, variant)
        # "astc_shader", not "astc": the table scripts select ASTC encode runs by method "astc" and expect a bpp field.
        label = "small%d" % meta["hidden"]["small"] if which == "small" and meta["hidden"]["small"] != 16 else which
        rec = {"method": "astc_shader" if which == "astc" else "ours", "name": "p12_4_shader_%s_taps%d_%s" % (label, taps, variant),
               "shader_variant": variant,
               "material": material_tag(meta["material"]), "resolution": size, "mip": "0 only",
               "device": "Metal fragment shader, " + t["device"], "frames": frames, "pixels_per_frame": t["pixels"],
               "gpu_ms_per_frame": t["median_ms"], "gpu_ms_min": t["min_ms"], "gpu_ms_max": t["max_ms"],
               "gpu_ns_per_pixel": t["median_ms"] * 1e6 / t["pixels"], "decodes_per_pixel": 0 if which == "astc" else taps,
               "folder": folder}
        if which != "astc":
            rec["mlp_madds_per_decode"] = madds[which]
        if which != "astc" and taps == 1:
            shader = np.fromfile(os.path.join(data, "shader_%s_%s.u8" % (which, variant)), np.uint8).reshape(size, size, 8)
            torch_out = np.fromfile(os.path.join(data, "torch_%s.u8" % which), np.uint8).reshape(size, size, 8)
            diff = np.abs(shader.astype(np.int16) - torch_out.astype(np.int16))
            rec.update({"share_equal_to_torch": float((diff == 0).mean()), "share_within_1_of_torch": float((diff <= 1).mean()),
                        "max_diff_to_torch": int(diff.max()), "torch_psnr_all": metrics.evaluate(ref, torch_out)["psnr_all"],
                        **metrics.evaluate(ref, shader)})
        rec["run_id"] = log_run(rec)
        extra = ""
        if "psnr_all" in rec:
            extra = "  PSNR %.2f dB (PyTorch %.2f), %.3f%% of values within 1 step, largest difference %d" % (
                rec["psnr_all"], rec["torch_psnr_all"], 100 * rec["share_within_1_of_torch"], rec["max_diff_to_torch"])
        print("%s %-32s %7.3f ms per %dx%d frame  %6.3f ns per pixel%s" % (
            rec["run_id"], rec["name"], rec["gpu_ms_per_frame"], size, size, rec["gpu_ns_per_pixel"], extra), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2])
    else:
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
