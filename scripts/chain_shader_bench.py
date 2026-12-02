"""P13.3: the mip chain decoder as a Metal shader with a trilinear lookup (shader/chain_bench.swift): check, time, log.

Usage: scripts/chain_shader_bench.py export FOLDER    FOLDER = a chain folder with two decoders (compress.py --mips --two-decoders)
       scripts/chain_shader_bench.py run FOLDER [FRAMES]
       scripts/chain_shader_bench.py stochastic FOLDER [FRAMES]     P14.3: one decode per pixel, frames averaged
       scripts/chain_shader_bench.py quad FOLDER [FRAMES]           P15.2: quad-shared filtering, one or two decodes per pixel
       scripts/chain_shader_bench.py cache FOLDER [FRAMES]          P15.3: sample a cache of decoded texels through a page table
Two scenes at 1920x1080:
  plane  the ground plane of scripts/render_plane.py: each pixel's mip level comes from the perspective (most are far levels)
  wall   the worst case: every pixel shows the material between level 0 and level 1, so every pixel needs 8 decodes
export writes FOLDER/shader/: the first latent grid as 16-bit texels, the smaller grids as 32-bit texels, the weights,
the per-pixel lookup (u, v, level, hit) of both scenes, and the same views computed in Python (the reference for the check).
The GPU must be idle during `run`.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_plane as rp  # noqa: E402
from ntc import mip_container  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import log_run  # noqa: E402
from render_plane_trilinear import trilinear  # noqa: E402

BINARY, W, H, REST_WIDTH = "out/chain_bench", 1920, 1080, 256
TILE = 64                                                # P15.3: the cache is organised in tiles of 64x64 texels


def scenes(size):
    rp.W, rp.H = W, H                                    # the camera of render_plane.py at 1080p
    u, v, lod, hit = rp.plane_lookup(size, 4.0)
    yy, xx = np.mgrid[0:H, 0:W]
    return {"plane": (u, v, np.where(hit, lod, 0.0), hit),
            "wall": (xx + 0.5, yy + 0.5, np.full((H, W), 0.5), np.ones((H, W), bool))}


def export(folder):
    model = mip_container.load(folder)
    out = os.path.join(folder, "shader")
    os.makedirs(out, exist_ok=True)
    codes = np.round((model.table.detach() * model.row_steps).numpy()).astype(np.uint32)   # integer code of every latent
    g0 = int(model.gsize[0])
    first = g0 * g0
    assert model.ch == 8 and model.bits == 2 and model.low_bits == 4, "the shader packs 8x2 bits and 8x4 bits"
    sum(codes[:first, k] << (2 * k) for k in range(8)).astype("<u2").tofile(os.path.join(out, "latents0.r16"))
    rest = sum(codes[first:, k] << (4 * k) for k in range(8)).astype("<u4")
    rest = np.concatenate([rest, np.zeros(-len(rest) % REST_WIDTH, "<u4")])            # pad to whole rows of the texture
    rest.tofile(os.path.join(out, "latents_rest.r32"))
    for name, mlp in (("big", model.mlp), ("small", model.aux)):
        flat = np.concatenate([p.detach().numpy().ravel() for p in mlp.parameters()])
        flat.astype("<f4").tofile(os.path.join(out, name + ".f32"))
        flat.astype("<f2").tofile(os.path.join(out, name + ".f16"))
    ref = build_mips(load_material(model.cfg["material"], model.cfg.get("size"))[0])
    chains = {"big": [model.decode_level(k) for k in range(len(ref))]}
    model.use_aux = True
    chains["small"] = [model.decode_level(k) for k in range(len(ref))]
    meta_scenes = {}
    for name, (u, v, lod, hit) in scenes(model.size).items():
        np.stack([u, v, lod, hit], axis=-1).astype("<f4").tofile(os.path.join(out, "look_%s.f32" % name))
        ref_view, lo, frac = trilinear(ref, u, v, lod)
        np.save(os.path.join(out, "ref_%s.npy" % name), ref_view.astype(np.float32))
        meta_scenes[name] = {"hit_share": float(hit.mean()), "decodes_per_pixel": float((hit * 4 * (1 + (frac > 0))).mean())}
        for which, chain in chains.items():
            view = trilinear(chain, u, v, lod)[0]
            np.round(view).astype(np.uint8).tofile(os.path.join(out, "py_%s_%s.u8" % (which, name)))
            meta_scenes[name]["python_psnr_" + which] = rp.psnr(ref_view, view, hit)
    tag = material_tag(model.cfg["material"])
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}[tag]
    blocks = [r for r in map(json.loads, open("results/runs.jsonl")) if r["run_id"] == same][0]["config"]["blocks"]
    astc_dir = os.path.abspath("runs_cache/astc_chain_%s_%d" % (tag, model.size))
    meta = {"size": model.size, "width": W, "height": H, "n_levels": model.n_levels, "in_dim": 4 * 8 + 12 + model.n_levels,
            "gsize": [int(g) for g in model.gsize], "goff": [0] + [int(o) - first for o in model.goff[1:]], "rest_width": REST_WIDTH,
            "hidden": {"big": model.cfg["hidden"][0], "small": model.cfg["aux_hidden"][0]}, "material": model.cfg["material"],
            "latent_texture_bytes": first * 2 + int(rest.nbytes), "source_folder": folder, "scenes": meta_scenes, "astc_run": same,
            "astc": [{"block": blocks[t], "levels": ["%s/level%d/%s_%s.astc" % (astc_dir, k, t, blocks[t]) for k in range(model.n_levels)]}
                     for t in ("color", "normal", "packed")]}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("wrote %s: latent textures %d bytes; decodes per pixel: plane %.2f, wall %.2f" % (
        out, meta["latent_texture_bytes"], meta_scenes["plane"]["decodes_per_pixel"], meta_scenes["wall"]["decodes_per_pixel"]))


def run(folder, frames):
    data = os.path.join(folder, "shader")
    if not os.path.exists(BINARY) or os.path.getmtime(BINARY) < os.path.getmtime("shader/chain_bench.swift"):
        subprocess.run(["swiftc", "-O", "shader/chain_bench.swift", "-o", BINARY], check=True)
    meta = json.load(open(os.path.join(data, "meta.json")))
    look = {name: np.fromfile(os.path.join(data, "look_%s.f32" % name), "<f4").reshape(H, W, 4) for name in ("plane", "wall")}
    for scene in ("plane", "wall"):
        hit = look[scene][..., 3] > 0.5
        ref_view = np.load(os.path.join(data, "ref_%s.npy" % scene))
        for which, real in (("big", "float"), ("small", "float"), ("big", "half"), ("small", "half"), ("astc", "hardware")):
            line = subprocess.run([BINARY, data, which, scene, str(frames), real if which != "astc" else "half"],
                                  check=True, capture_output=True, text=True).stdout
            t = json.loads(line.strip().splitlines()[-1])
            label = which if which != "small" else "small%d" % meta["hidden"]["small"]
            rec = {"method": "astc_shader" if which == "astc" else "ours", "name": "p13_3_chain_shader_%s_%s_%s" % (label, scene, real),
                   "material": material_tag(meta["material"]), "resolution": meta["size"],
                   "mip": "full chain, trilinear lookup, %s scene at %dx%d" % (scene, W, H), "device": "Metal fragment shader, " + t["device"],
                   "frames": frames, "pixels_per_frame": t["pixels"], "gpu_ms_per_frame": t["median_ms"], "gpu_ms_min": t["min_ms"],
                   "gpu_ms_max": t["max_ms"], "share_of_pixels_showing_the_material": meta["scenes"][scene]["hit_share"],
                   "decodes_per_pixel": 0 if which == "astc" else meta["scenes"][scene]["decodes_per_pixel"], "folder": folder}
            extra = ""
            if which != "astc":
                shader = np.fromfile(os.path.join(data, "shader_%s_%s_%s.u8" % (which, scene, real)), np.uint8).reshape(H, W, 8)
                py = np.fromfile(os.path.join(data, "py_%s_%s.u8" % (which, scene)), np.uint8).reshape(H, W, 8)
                diff = np.abs(shader.astype(np.int16) - py.astype(np.int16))[hit]
                rec.update({"view_psnr_all": rp.psnr(ref_view, shader, hit), "python_view_psnr_all": meta["scenes"][scene]["python_psnr_" + which],
                            "share_equal_to_python": float((diff == 0).mean()), "share_within_1_of_python": float((diff <= 1).mean()),
                            "max_diff_to_python": int(diff.max())})
                extra = "  view PSNR %.2f dB (Python %.2f), %.2f%% of values within 1 step of Python, largest difference %d" % (
                    rec["view_psnr_all"], rec["python_view_psnr_all"], 100 * rec["share_within_1_of_python"], rec["max_diff_to_python"])
            rec["run_id"] = log_run(rec)
            print("%s %-44s %8.3f ms per %dx%d frame%s" % (rec["run_id"], rec["name"], rec["gpu_ms_per_frame"], W, H, extra), flush=True)


def run_stochastic(folder, frames):
    """P14.3: one decode per pixel with stochastic filtering. Times both scenes; checks the mean of 16 shader frames
    of the plane scene against the same thing computed in Python (scripts/render_plane_stochastic.py, R3 sequence)."""
    import render_plane_stochastic as st
    data = os.path.join(folder, "shader")
    subprocess.run(["swiftc", "-O", "shader/chain_bench.swift", "-o", BINARY], check=True)
    meta = json.load(open(os.path.join(data, "meta.json")))
    model = mip_container.load(folder)
    n_levels = model.n_levels
    chains = {"big": [model.decode_level(k) for k in range(n_levels)]}
    model.use_aux = True
    chains["small"] = [model.decode_level(k) for k in range(n_levels)]
    for scene in ("plane", "wall"):
        look = np.fromfile(os.path.join(data, "look_%s.f32" % scene), "<f4").reshape(H, W, 4).astype(np.float64)
        u, v, lod, hit = look[..., 0], look[..., 1], look[..., 2], look[..., 3] > 0.5
        ref_view = np.load(os.path.join(data, "ref_%s.npy" % scene))
        offset = np.random.default_rng(0).random((3, H, W))
        for which in ("big", "small"):
            line = subprocess.run([BINARY, data, which, scene, str(frames), "half", "stochastic"], check=True, capture_output=True, text=True).stdout
            t = json.loads(line.strip().splitlines()[-1])
            py_sum = np.zeros((H, W, 8))
            for f in range(1, 17):                                   # the same 16 frames in Python, with its own offsets
                level, x, y = st.choose(u, v, lod, n_levels, model.size, [(offset[i] + f * st.R3[i]) % 1.0 for i in range(3)])
                py_sum += st.fetch(chains[which], level, x, y)
            shader = np.fromfile(os.path.join(data, "shader_%s_%s_half_stoch16.f32" % (which, scene)), "<f4").reshape(H, W, 8)
            label = which if which != "small" else "small%d" % meta["hidden"]["small"]
            rec = {"method": "ours", "name": "p14_3_shader_%s_%s_stochastic" % (label, scene), "material": material_tag(meta["material"]),
                   "resolution": meta["size"], "mip": "full chain, stochastic filtering, one decode per pixel, %s scene at %dx%d" % (scene, W, H),
                   "device": "Metal fragment shader, " + t["device"], "frames": frames, "pixels_per_frame": t["pixels"],
                   "gpu_ms_per_frame": t["median_ms"], "gpu_ms_min": t["min_ms"], "gpu_ms_max": t["max_ms"],
                   "share_of_pixels_showing_the_material": float(hit.mean()), "decodes_per_pixel": float(hit.mean()), "folder": folder,
                   "view_psnr_all_mean_of_16_frames": rp.psnr(ref_view, shader, hit),
                   "python_view_psnr_all_mean_of_16_frames": rp.psnr(ref_view, py_sum / 16.0, hit)}
            rec["run_id"] = log_run(rec)
            print("%s %-44s %8.3f ms per %dx%d frame  mean of 16 frames: %.2f dB (Python: %.2f dB)" % (
                rec["run_id"], rec["name"], rec["gpu_ms_per_frame"], W, H, rec["view_psnr_all_mean_of_16_frames"],
                rec["python_view_psnr_all_mean_of_16_frames"]), flush=True)


def export_cache(folder):
    """P15.3: the decoded chain as a texel cache. Every level is stored in one RGBA8 pair (channels 0-3 and 4-7) with a
    1-texel wrapped border, level 0 on the left and the other levels in a column to its right. The page table has one
    entry per 64x64 tile per level: where that tile starts in the cache. Here every tile is present (a full cache);
    a real cache would hold only the tiles in view, in any order. The per-pixel work is the same."""
    data = os.path.join(folder, "shader")
    meta = json.load(open(os.path.join(data, "meta.json")))
    model = mip_container.load(folder)
    size, n = model.size, model.n_levels
    origins, y = [(0, 0)], 0
    for k in range(1, n):
        origins.append((size + 2, y))
        y += (size >> k) + 2
    width, height = size + 2 + (size >> 1) + 2, max(size + 2, y)
    counts = [max(1, (size >> k) // TILE) for k in range(n)]                 # tiles per axis on each level
    page_row = [int(sum(counts[:k])) for k in range(n)]
    page = np.zeros((sum(counts), counts[0], 2), "<u2")
    for k in range(n):
        tile = min(TILE, size >> k)
        ty, tx = np.mgrid[0:counts[k], 0:counts[k]]
        page[page_row[k]:page_row[k] + counts[k], :counts[k], 0] = origins[k][0] + 1 + tx * tile
        page[page_row[k]:page_row[k] + counts[k], :counts[k], 1] = origins[k][1] + 1 + ty * tile
    page.tofile(os.path.join(data, "cache_page.rg16"))
    for which in ("big", "small"):
        model.use_aux = which == "small"
        atlas = np.zeros((height, width, 8), np.uint8)
        for k in range(n):
            s = size >> k
            ox, oy = origins[k]
            atlas[oy:oy + s + 2, ox:ox + s + 2] = np.pad(model.decode_level(k), ((1, 1), (1, 1), (0, 0)), mode="wrap")
        atlas[..., 0:4].tofile(os.path.join(data, "cache_%s_a.rgba8" % which))
        atlas[..., 4:8].tofile(os.path.join(data, "cache_%s_b.rgba8" % which))
    meta["cache"] = {"width": width, "height": height, "tile": TILE, "page_width": counts[0], "page_row": page_row,
                     "bytes_full_chain": int(width * height * 8), "page_table_bytes": int(page.nbytes)}
    json.dump(meta, open(os.path.join(data, "meta.json"), "w"), indent=1)
    print("wrote the cache textures: %dx%d texels x 8 bytes, page table %d bytes" % (width, height, page.nbytes))


def run_cache(folder, frames):
    """P15.3: time the sampling pass of a texel cache (no decoder in it) and check it against the trilinear view in Python.
    ASTC with hardware trilinear is timed in the same session for comparison."""
    data = os.path.join(folder, "shader")
    subprocess.run(["swiftc", "-O", "shader/chain_bench.swift", "-o", BINARY], check=True)
    export_cache(folder)
    meta = json.load(open(os.path.join(data, "meta.json")))
    for scene in ("plane", "wall"):
        look = np.fromfile(os.path.join(data, "look_%s.f32" % scene), "<f4").reshape(H, W, 4)
        hit = look[..., 3] > 0.5
        ref_view = np.load(os.path.join(data, "ref_%s.npy" % scene))
        for which in ("big", "small", "astc"):
            line = subprocess.run([BINARY, data, which, scene, str(frames), "half"] + ([] if which == "astc" else ["cache"]),
                                  check=True, capture_output=True, text=True).stdout
            t = json.loads(line.strip().splitlines()[-1])
            label = which if which != "small" else "small%d" % meta["hidden"]["small"]
            rec = {"method": "astc_shader" if which == "astc" else "ours", "name": "p15_3_shader_%s_%s" % ("astc" if which == "astc" else "cache_" + label, scene),
                   "material": material_tag(meta["material"]), "resolution": meta["size"], "device": "Metal fragment shader, " + t["device"],
                   "mip": "full chain, %s, %s scene at %dx%d" % ("hardware trilinear, three ASTC textures" if which == "astc" else
                                                               "texel cache: 2 page-table reads and 4 hardware bilinear samples per pixel", scene, W, H),
                   "frames": frames, "pixels_per_frame": t["pixels"], "gpu_ms_per_frame": t["median_ms"], "gpu_ms_min": t["min_ms"],
                   "gpu_ms_max": t["max_ms"], "share_of_pixels_showing_the_material": float(hit.mean()), "decodes_per_pixel": 0, "folder": folder}
            extra = ""
            if which != "astc":
                shader = np.fromfile(os.path.join(data, "shader_%s_%s_half_cache.u8" % (which, scene)), np.uint8).reshape(H, W, 8)
                py = np.fromfile(os.path.join(data, "py_%s_%s.u8" % (which, scene)), np.uint8).reshape(H, W, 8)
                diff = np.abs(shader.astype(np.int16) - py.astype(np.int16))[hit]
                rec.update({"view_psnr_all": rp.psnr(ref_view, shader, hit), "python_view_psnr_all": meta["scenes"][scene]["python_psnr_" + which],
                            "share_within_1_of_python": float((diff <= 1).mean()), "max_diff_to_python": int(diff.max()),
                            "cache_bytes_full_chain": meta["cache"]["bytes_full_chain"]})
                extra = "  view PSNR %.2f dB (Python trilinear %.2f), %.2f%% within 1 step, largest difference %d" % (
                    rec["view_psnr_all"], rec["python_view_psnr_all"], 100 * rec["share_within_1_of_python"], rec["max_diff_to_python"])
            rec["run_id"] = log_run(rec)
            print("%s %-36s %8.3f ms per %dx%d frame%s" % (rec["run_id"], rec["name"], rec["gpu_ms_per_frame"], W, H, extra), flush=True)


def run_quad(folder, frames):
    """P15.2: quad-shared filtering in the shader (the four pixels of a quad share four decoded texels through dfdx and
    dfdy). Times both scenes with one block (quad1) and two blocks (quad2), and checks every pixel against the same rule
    computed in Python (scripts/render_plane_quad.py, rules "near" and "two")."""
    import render_plane_quad as rq
    data = os.path.join(folder, "shader")
    subprocess.run(["swiftc", "-O", "shader/chain_bench.swift", "-o", BINARY], check=True)
    meta = json.load(open(os.path.join(data, "meta.json")))
    model = mip_container.load(folder)
    n_levels = model.n_levels
    chains = {"big": [model.decode_level(k) for k in range(n_levels)]}
    model.use_aux = True
    chains["small"] = [model.decode_level(k) for k in range(n_levels)]
    for scene in ("plane", "wall"):
        look = np.fromfile(os.path.join(data, "look_%s.f32" % scene), "<f4").reshape(H, W, 4).astype(np.float64)
        u, v, lod, hit = look[..., 0], look[..., 1], look[..., 2], look[..., 3] > 0.5
        ref_view = np.load(os.path.join(data, "ref_%s.npy" % scene))
        for which in ("big", "small"):
            for mode, rule in (("quad1", "near"), ("quad2", "two")):
                line = subprocess.run([BINARY, data, which, scene, str(frames), "half", mode], check=True, capture_output=True, text=True).stdout
                t = json.loads(line.strip().splitlines()[-1])
                py = np.round(rq.blocks(rule, chains[which], u, v, lod, n_levels, model.size))
                shader = np.fromfile(os.path.join(data, "shader_%s_%s_half_%s.u8" % (which, scene, mode)), np.uint8).reshape(H, W, 8)
                diff = np.abs(shader.astype(np.int16) - py.astype(np.int16))[hit]
                label = which if which != "small" else "small%d" % meta["hidden"]["small"]
                rec = {"method": "ours", "name": "p15_2_shader_%s_%s_%s" % (label, scene, mode), "material": material_tag(meta["material"]),
                       "resolution": meta["size"], "device": "Metal fragment shader, " + t["device"],
                       "mip": "full chain, quad-shared filtering (%s), %d decode(s) per pixel, %s scene at %dx%d" % (rule, int(mode[-1]), scene, W, H),
                       "frames": frames, "pixels_per_frame": t["pixels"], "gpu_ms_per_frame": t["median_ms"], "gpu_ms_min": t["min_ms"],
                       "gpu_ms_max": t["max_ms"], "share_of_pixels_showing_the_material": float(hit.mean()), "decodes_per_pixel": int(mode[-1]),
                       "folder": folder, "view_psnr_all": rp.psnr(ref_view, shader, hit), "python_view_psnr_all": rp.psnr(ref_view, py, hit),
                       "share_equal_to_python": float((diff == 0).mean()), "share_within_1_of_python": float((diff <= 1).mean()),
                       "max_diff_to_python": int(diff.max())}
                rec["run_id"] = log_run(rec)
                print("%s %-40s %8.3f ms per %dx%d frame  view PSNR %.2f dB (Python %.2f), %.2f%% within 1 step of Python, largest difference %d" % (
                    rec["run_id"], rec["name"], rec["gpu_ms_per_frame"], W, H, rec["view_psnr_all"], rec["python_view_psnr_all"],
                    100 * rec["share_within_1_of_python"], rec["max_diff_to_python"]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2])
    elif sys.argv[1] == "stochastic":
        run_stochastic(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
    elif sys.argv[1] == "quad":
        run_quad(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
    elif sys.argv[1] == "cache":
        run_cache(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
    else:
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
