"""P22: the decoder of codec A v2 as a Metal shader (shader/v2_bench.swift): export, check against PyTorch, time, log.

Usage: scripts/v2_shader_bench.py export MODEL_FOLDER DATA_FOLDER   a folder of ntc/mip_layers_container.py (v2) or of
                                                                    ntc/mip_container.py (the headline recipe)
       scripts/v2_shader_bench.py run DATA_FOLDER LABEL [FRAMES]    LABEL goes into the record names
       scripts/v2_shader_bench.py astc OLD_DATA_FOLDER [FRAMES]     ASTC, hardware trilinear, in the same session
       scripts/v2_shader_bench.py phone LABEL=DATA_FOLDER ...       the data of the phone app's v2 stage (Data/chain)
       scripts/v2_shader_bench.py shapes 64-48-32 32-32-16 ...      P24: the decode time of other decoder sizes (untrained files)
The same shader code reads both recipes, so their times can be compared: run both in the same session, with the GPU idle.

Scenes (all timed with REAL = half, the precision of the stored weights; `float` once more for the check):
  full0   one decode per pixel: all 2048x2048 texels of level 0. The work of filling a texel cache.
  plane   the ground plane of scripts/render_plane.py at 1920x1080, trilinear (most pixels show far levels)
  wall    1920x1080, every pixel between level 0 and level 1: 8 decodes per pixel, all with the near decoder
  wall12  1920x1080, every pixel between level 1 and level 2: 4 decodes with each of v2's two decoders
The check: every texel the shader writes is compared with the PyTorch decode of the same file (decode_level, then the
same trilinear blend in numpy, scripts/render_plane_trilinear.py). Records: results/runs.jsonl, names p22_shader_*.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_plane as rp  # noqa: E402
from chain_shader_bench import H, W, scenes  # noqa: E402
from ntc import mip_container, mip_layers_container  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import log_run  # noqa: E402
from render_plane_trilinear import trilinear  # noqa: E402

BINARY, SOURCE, REST_WIDTH = "out/v2_bench", "shader/v2_bench.swift", 256
SCENES = ("full0", "plane", "wall", "wall12")


def load(folder):
    header = json.load(open(os.path.join(folder, "header.json")))
    return (mip_layers_container if header.get("layered") else mip_container).load(folder)


def layers_of(model):
    """(layer, table, steps per row, gsize, goff) of each layer of grids. The headline codec is one layer."""
    if hasattr(model, "layers"):
        return [(l, model.tables[i], getattr(model, "steps%d" % i), getattr(model, "gsize%d" % i), getattr(model, "goff%d" % i))
                for i, l in enumerate(model.layers)]
    one = {"shift": 1, "ch": model.ch, "bits": model.bits, "low_bits": model.low_bits, "blend": False}
    return [(one, model.table, model.row_steps, model.gsize, model.goff)]


def export(model_folder, data):
    model = load(model_folder)
    os.makedirs(data, exist_ok=True)
    meta_layers, at = [], 0
    for i, (layer, table, steps, gsize, goff) in enumerate(layers_of(model)):
        ch, bits, low = layer["ch"], layer["bits"], layer.get("low_bits") or layer["bits"]
        assert ch * bits <= 16 and ch * low <= 32, "the shader packs a first grid in 16 bits and a smaller grid in 32 bits"
        codes = np.round((table.detach() * steps).cpu().numpy()).astype(np.uint64)
        g0 = int(gsize[0])
        first = g0 * g0
        sum(codes[:first, c] << np.uint64(bits * c) for c in range(ch)).astype("<u2").tofile(os.path.join(data, "latents%d_first.r16" % i))
        rest = sum(codes[first:, c] << np.uint64(low * c) for c in range(ch)).astype("<u4")
        np.concatenate([rest, np.zeros(-len(rest) % REST_WIDTH, "<u4")]).tofile(os.path.join(data, "latents%d_rest.r32" % i))
        blend = bool(layer.get("blend"))
        fine = layer.get("fine_from")                                       # P30: v3, finer grids from this pair on
        assert (layer.get("fine_bits") or low) == low, "the shader reads the finer grids with low_bits"
        meta_layers.append({"shift": layer["shift"], "ch": ch, "bits": bits, "low": low, "blend": int(blend), "at": at,
                            "fine": 99 if fine is None else int(fine),
                            "gsize": [int(x) for x in gsize], "goff": [0] + [int(o) - first for o in goff[1:]]})
        at += ch * (1 if blend else 4)
    far = getattr(model, "mlp_far", None)
    for name, mlp in (("near", model.mlp), ("far", far if far is not None else model.mlp)):
        flat = np.concatenate([p.detach().cpu().numpy().ravel() for p in mlp.parameters()])
        flat.astype("<f4").tofile(os.path.join(data, name + ".f32"))
        flat.astype("<f2").tofile(os.path.join(data, name + ".f16"))
    hidden = [m.out_features for m in model.mlp if hasattr(m, "out_features")][:-1]
    hidden_far = [m.out_features for m in (far if far is not None else model.mlp) if hasattr(m, "out_features")][:-1]
    for h in (hidden, hidden_far):
        assert len(h) in (2, 3) and all(x % 4 == 0 for x in h), "the shader has two or three hidden layers of 4n units"
    chain = [model.decode_level(k) for k in range(model.n_levels)]          # PyTorch, from the files: the reference for the check
    ref = build_mips(load_material(model.cfg["material"], model.cfg.get("size"))[0])
    looks = scenes(model.size)
    yy, xx = np.mgrid[0:H, 0:W]
    looks["wall12"] = (2.0 * (xx + 0.5), 2.0 * (yy + 0.5), np.full((H, W), 1.5), np.ones((H, W), bool))
    meta_scenes = {"full0": {"decodes_per_pixel": 1.0, "hit_share": 1.0,
                             "python_psnr": rp.psnr(ref[0].astype(np.float64), chain[0].astype(np.float64), np.ones(ref[0].shape[:2], bool))}}
    np.asarray(chain[0], np.uint8).tofile(os.path.join(data, "py_full0.u8"))
    for name, (u, v, lod, hit) in looks.items():
        np.stack([u, v, lod, hit], axis=-1).astype("<f4").tofile(os.path.join(data, "look_%s.f32" % name))
        ref_view, lo, frac = trilinear(ref, u, v, lod)
        np.save(os.path.join(data, "ref_%s.npy" % name), ref_view.astype(np.float32))
        view = trilinear(chain, u, v, lod)[0]
        np.round(view).astype(np.uint8).tofile(os.path.join(data, "py_%s.u8" % name))
        meta_scenes[name] = {"hit_share": float(hit.mean()), "decodes_per_pixel": float((hit * 4 * (1 + (frac > 0))).mean()),
                             "python_psnr": rp.psnr(ref_view, view, hit)}
    latent_inputs = at
    meta = {"size": model.size, "width": W, "height": H, "n_levels": model.n_levels, "rest_width": REST_WIDTH,
            "layers": meta_layers, "latent_inputs": latent_inputs, "in_dim": latent_inputs + 12 + model.n_levels,
            "hidden": hidden, "hidden_far": hidden_far,
            "mlp_madds_far": model.mlp_madds(far) if far is not None else model.mlp_madds(), "far_from": int(getattr(model, "far_from", 0) or 99), "material": model.cfg["material"],
            "model_folder": os.path.relpath(model_folder), "mlp_madds": model.mlp_madds(), "scenes": meta_scenes,
            "latent_texture_bytes": int(sum(os.path.getsize(os.path.join(data, f)) for f in os.listdir(data) if f.startswith("latents")))}
    json.dump(meta, open(os.path.join(data, "meta.json"), "w"), indent=1)
    print("wrote %s: %d layer(s), inputs %d, hidden %s, far decoder from level %s, latent textures %d bytes" % (
        data, len(meta_layers), meta["in_dim"], hidden, meta["far_from"], meta["latent_texture_bytes"]))


def run(data, label, frames):
    if not os.path.exists(BINARY) or os.path.getmtime(BINARY) < os.path.getmtime(SOURCE):
        subprocess.run(["swiftc", "-O", SOURCE, "-o", BINARY], check=True)
    meta = json.load(open(os.path.join(data, "meta.json")))
    for scene in SCENES:
        full = scene.startswith("full")
        shape = (meta["size"], meta["size"]) if full else (H, W)
        if full:
            ref_view = build_mips(load_material(meta["material"], None)[0])[0].astype(np.float32)
            hit = np.ones(shape, bool)
        else:
            ref_view = np.load(os.path.join(data, "ref_%s.npy" % scene))
            hit = np.fromfile(os.path.join(data, "look_%s.f32" % scene), "<f4").reshape(H, W, 4)[..., 3] > 0.5
        py = np.fromfile(os.path.join(data, "py_%s.u8" % scene), np.uint8).reshape(*shape, 8)
        for real in ("float", "half"):
            line = subprocess.run([BINARY, data, scene, str(frames), real], check=True, capture_output=True, text=True).stdout
            t = json.loads(line.strip().splitlines()[-1])
            shader = np.fromfile(os.path.join(data, "shader_%s_%s.u8" % (scene, real)), np.uint8).reshape(*shape, 8)
            diff = np.abs(shader.astype(np.int16) - py.astype(np.int16))[hit]
            rec = {"method": "ours", "name": "%s_shader_%s_%s_%s" % (os.environ.get("PREFIX", "p22"), label, scene, real), "material": material_tag(meta["material"]),
                   "resolution": meta["size"], "device": "Metal fragment shader, " + t["device"],
                   "mip": ("level 0, one decode per texel, %dx%d" % shape) if full else "full chain, trilinear lookup, %s scene at %dx%d" % (scene, W, H),
                   "frames": frames, "pixels_per_frame": t["pixels"], "gpu_ms_per_frame": t["median_ms"], "gpu_ms_min": t["min_ms"],
                   "gpu_ms_max": t["max_ms"], "share_of_pixels_showing_the_material": meta["scenes"][scene]["hit_share"],
                   "decodes_per_pixel": meta["scenes"][scene]["decodes_per_pixel"], "mlp_madds": meta["mlp_madds"], "hidden": meta["hidden"],
                   "hidden_far": meta.get("hidden_far", meta["hidden"]), "mlp_madds_far": meta.get("mlp_madds_far", meta["mlp_madds"]),
                   "layers": meta["layers"], "far_from": meta["far_from"], "model_folder": meta["model_folder"],
                   "view_psnr_all": rp.psnr(ref_view, shader, hit), "python_view_psnr_all": meta["scenes"][scene]["python_psnr"],
                   "share_equal_to_python": float((diff == 0).mean()), "share_within_1_of_python": float((diff <= 1).mean()),
                   "max_diff_to_python": int(diff.max())}
            rec["run_id"] = "-" if os.environ.get("NOLOG") else log_run(rec)     # NOLOG=1: a check run, nothing logged
            print("%s %-36s %8.3f ms  view PSNR %.2f dB (PyTorch %.2f), %.2f%% equal, %.2f%% within 1 step, largest difference %d" % (
                rec["run_id"], rec["name"], rec["gpu_ms_per_frame"], rec["view_psnr_all"], rec["python_view_psnr_all"],
                100 * rec["share_equal_to_python"], 100 * rec["share_within_1_of_python"], rec["max_diff_to_python"]), flush=True)


def astc(old_data, frames):
    """ASTC in the same session, for the ratio: the hardware trilinear pass of shader/chain_bench.swift (three ASTC textures
    with mip chains), with the data folder of scripts/chain_shader_bench.py export. Scenes plane and wall."""
    binary = "out/chain_bench"
    if not os.path.exists(binary) or os.path.getmtime(binary) < os.path.getmtime("shader/chain_bench.swift"):
        subprocess.run(["swiftc", "-O", "shader/chain_bench.swift", "-o", binary], check=True)
    meta = json.load(open(os.path.join(old_data, "meta.json")))
    for scene in ("plane", "wall"):
        line = subprocess.run([binary, old_data, "astc", scene, str(frames), "half"], check=True, capture_output=True, text=True).stdout
        t = json.loads(line.strip().splitlines()[-1])
        rec = {"method": "astc_shader", "name": "p22_shader_astc_%s" % scene, "material": material_tag(meta["material"]),
               "resolution": meta["size"], "device": "Metal fragment shader, " + t["device"],
               "mip": "full chain, hardware trilinear, three ASTC textures (%s), %s scene at %dx%d" % (
                   ", ".join(e["block"] for e in meta["astc"]), scene, W, H),
               "frames": frames, "pixels_per_frame": t["pixels"], "gpu_ms_per_frame": t["median_ms"], "gpu_ms_min": t["min_ms"],
               "gpu_ms_max": t["max_ms"], "decodes_per_pixel": 0}
        rec["run_id"] = "-" if os.environ.get("NOLOG") else log_run(rec)
        print("%s %-36s %8.3f ms" % (rec["run_id"], rec["name"], rec["gpu_ms_per_frame"]), flush=True)


def shapes(specs, frames):
    """P24: the decode time of other decoder sizes for the v2 grids. The time depends on the shape and not on the weights,
    so each shape is an UNTRAINED file (random weights, rounded latents) of the hutong wall: its picture means nothing,
    and only the times and the check against PyTorch count. A spec is the hidden layers, for example 32-32-16; the near
    and the far decoder have the same shape here. Files in out/p24_shapes/<spec>/."""
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    from p20_reserves import V2
    from ntc.mip_layers import LayeredMipCodec
    for spec in specs:
        hidden = [int(h) for h in spec.split("-")]
        folder, data = "out/p24_shapes/%s/model" % spec, "out/p24_shapes/%s/data" % spec
        torch.manual_seed(0)
        cfg = {**V2, "hidden": hidden, "material": "textures/hutong_wall/material.json", "size": None, "name": "p24_shape_" + spec}
        model = LayeredMipCodec(cfg, 2048)
        model.freeze()
        mip_layers_container.save(model, folder, "fp16")
        export(folder, data)
        run(data, "shape_" + spec, frames)


def phone(data_folders, out="phone/GreybrickBench.swiftpm/Data/chain", rows_step=8):
    """The data of the phone app's v2 stage (phone/GreybrickBench.swiftpm/Core/ChainBench.swift): for each exported data
    folder (LABEL=FOLDER), the latents, the half weights and the PyTorch results of full0, wall and wall12 on every
    rows_step-th row. ASTC comes from the app's decode stage (Data/decode/astc), written by scripts/phone_export.py."""
    import shutil
    os.makedirs(out, exist_ok=True)
    recipes, material = [], None
    for item in data_folders:
        label, data = item.split("=", 1)
        meta = json.load(open(os.path.join(data, "meta.json")))
        dest = os.path.join(out, label)
        os.makedirs(dest, exist_ok=True)
        for name in os.listdir(data):
            if name.startswith("latents") or name in ("near.f16", "far.f16"):
                shutil.copy(os.path.join(data, name), os.path.join(dest, name))
        for scene in ("full0", "wall", "wall12"):
            shape = (meta["size"], meta["size"]) if scene == "full0" else (H, W)
            py = np.fromfile(os.path.join(data, "py_%s.u8" % scene), np.uint8).reshape(*shape, 8)
            np.ascontiguousarray(py[::rows_step]).tofile(os.path.join(dest, "ref_%s.u8" % scene))
        keep = ("size", "n_levels", "rest_width", "layers", "latent_inputs", "in_dim", "hidden", "far_from", "mlp_madds", "material", "model_folder",
                "hidden_far", "mlp_madds_far")
        meta = {"hidden_far": meta["hidden"], "mlp_madds_far": meta["mlp_madds"], **meta}     # data folders of P22 have one shape
        json.dump({k: meta[k] for k in keep}, open(os.path.join(dest, "meta.json"), "w"), indent=1)
        recipes.append({"label": label, "folder": label})
        material = material_tag(meta["material"])
    decode = json.load(open(os.path.join(os.path.dirname(out), "decode", "meta.json")))
    assert decode["material"] == material, "the ASTC files of the decode stage are of another material"
    json.dump({"recipes": recipes, "width": W, "height": H, "rows_step": rows_step, "material": material, "astc_size": decode["size"],
               "astc": [{"block": e["block"], "file": "../decode/" + e["file"]} for e in decode["astc"]]},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    print("wrote %s: %s, %.1f MB" % (out, ", ".join(r["label"] for r in recipes), total / 2 ** 20))


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "shapes":
        shapes(sys.argv[2:], int(os.environ.get("FRAMES", "50")))
    elif sys.argv[1] == "phone":
        phone(sys.argv[2:])
    elif sys.argv[1] == "astc":
        astc(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
    else:
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 50)
