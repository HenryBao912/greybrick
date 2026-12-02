"""P15.3b: the texel cache as a working prototype (shader/cache_demo.swift): export a camera move, run it, check it, log it.

Usage: scripts/cache_demo.py export MOVE               walk | run | turn (as scripts/cache_sim.py); writes out/cache_demo/MOVE/
       scripts/cache_demo.py run FOLDER MOVE [REPEATS]  FOLDER = a two-decoder chain folder already exported by
                                                        scripts/chain_shader_bench.py export FOLDER
export: for each of 61 frames (frame 0, then one second at 60 frames per second) the per-pixel lookup (u, v, level, hit)
at 1920x1080, and the list of tiles that frame needs which are not yet in the cache, each with the slot it will be
decoded into. The view shows one 2048 material repeating, so a tile is a 64x64 piece of that material's mip chain.
run: the Metal program fills and samples the cache frame by frame, from an empty cache. Checked: the first and the last
frame against the trilinear view computed in Python from the decoded chain. The GPU must be idle.
       scripts/cache_demo.py loop FOLDER MOVE [BUDGET] [CAPACITY] [REPEATS]
loop (P15.4): the self-contained version. A 1/8-resolution feedback pass says which tiles are wanted, they are decoded
one frame later, at most BUDGET per frame (default 32), into a cache of CAPACITY tiles (default 628 = 21 MB) with
least-recently-seen eviction; a pixel whose tile is missing shows a coarser level. 61 frames of the move, then the
camera holds still for 30 frames. Every frame is compared with the image that has every tile present.
       scripts/cache_demo.py eight [BUDGET] [CAPACITY] [REPEATS]
eight (P15.5): the same loop with all eight materials in the view (each 2048x2048 repeat of the plane shows one of
them), eight sets of latents in memory and ONE cache. All three moves. The last frame is also checked against Python.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_plane as rp  # noqa: E402
from cache_sim import FPS, H, MOVES, N_LEVELS, SIZE, TEXELS_PER_M, TILE, W, WORLD_TILE  # noqa: E402
from ntc import mip_container  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import log_run  # noqa: E402
from render_plane_trilinear import trilinear  # noqa: E402

BINARY, SLOTS = "out/cache_demo_bin", 38                  # the cache texture holds 38 x 38 slots of 66 x 66 texels
EIGHT = ["hutong_wall", "acg_tiles101", "acg_ground054", "acg_woodfloor051", "acg_fabric061", "acg_rock035", "acg_bark012", "standin_bricks"]
COUNTS = [max(1, (SIZE >> k) // TILE) for k in range(N_LEVELS)]            # tiles per axis on each level
PAGE_ROW = [int(sum(COUNTS[:k])) for k in range(N_LEVELS)]


def tiles_needed(u, v, lod, hit):
    """Tiles the sampling pass will look up, as (level, tile x, tile y) rows. The same arithmetic as the shader, in
    32-bit floats, and a pixel that sits within 1/64 texel of a tile edge asks for both tiles (a safe superset)."""
    lod = np.clip(lod[hit], 0, N_LEVELS - 1)
    u, v = u[hit].astype(np.float32), v[hit].astype(np.float32)
    lo = np.floor(lod).astype(np.int64)
    keys = []
    for k, used in ((lo, np.ones(len(lo), bool)), (np.minimum(lo + 1, N_LEVELS - 1), lod > lo)):   # the upper level only if it has weight
        kk = k[used]
        size = (SIZE >> kk).astype(np.float32)
        tile = np.minimum(TILE, SIZE >> kk)
        ids = []
        for c in (u[used], v[used]):
            t = c / (2.0 ** kk).astype(np.float32)
            t = t - np.floor(t / size) * size
            ids.append([np.minimum(np.floor(t + d).astype(np.int64) % (SIZE >> kk) // tile, (SIZE >> kk) // tile - 1) for d in (-1 / 64, 1 / 64)])
        for ix in ids[0]:
            for iy in ids[1]:
                keys.append(np.unique((kk << 40) + (ix << 20) + iy))
    keys = np.unique(np.concatenate(keys))
    return np.stack([keys >> 40, (keys >> 20) & 0xFFFFF, keys & 0xFFFFF], axis=1)


def camera(move, f, u0, v0):
    speed, turn = MOVES[move]
    yaw = np.radians(turn) * f / FPS
    return u0 * np.cos(yaw) - v0 * np.sin(yaw), u0 * np.sin(yaw) + v0 * np.cos(yaw) + speed * TEXELS_PER_M * f / FPS


def export(move):
    out = "out/cache_demo/" + move
    os.makedirs(out, exist_ok=True)
    rp.W, rp.H, rp.PITCH_DEG = W, H, 25.0
    u0, v0, lod, hit = rp.plane_lookup(SIZE, WORLD_TILE)
    lod = np.where(hit, lod, 0.0)
    slot, rows, counts = {}, [], []
    for f in range(FPS + 1):
        u, v = camera(move, f, u0, v0)
        np.stack([u, v, lod, hit], axis=-1).astype("<f4").tofile(os.path.join(out, "look_%03d.f32" % f))
        new = [t for t in map(tuple, tiles_needed(u, v, lod, hit)) if t not in slot]
        for t in new:
            slot[t] = len(slot)
            rows.append([t[0], t[1], t[2], slot[t] % SLOTS * (TILE + 2), slot[t] // SLOTS * (TILE + 2), 0, 0, 0])
        counts.append(len(new))
    assert len(slot) <= SLOTS * SLOTS
    np.array(rows, "<i4").tofile(os.path.join(out, "tiles.i32"))
    json.dump({"move": move, "new_tiles": counts, "atlas": SLOTS * (TILE + 2), "tile": TILE, "page_width": COUNTS[0], "page_row": PAGE_ROW,
               "page_rows": int(sum(COUNTS)), "pixels_showing_the_plane": int(hit.sum())}, open(os.path.join(out, "demo.json"), "w"))
    print("%s: %d tiles in the first frame, %d after one second, new per frame mean %.1f most %d" % (
        move, counts[0], len(slot), np.mean(counts[1:]), max(counts[1:])))


def run(folder, move, repeats):
    data, out = os.path.join(folder, "shader"), "out/cache_demo/" + move
    subprocess.run(["swiftc", "-O", "shader/cache_demo.swift", "-o", BINARY], check=True)
    meta, demo = json.load(open(os.path.join(data, "meta.json"))), json.load(open(os.path.join(out, "demo.json")))
    model = mip_container.load(folder)
    ref = build_mips(load_material(model.cfg["material"], model.cfg.get("size"))[0])
    for which in ("big", "small"):
        model.use_aux = which == "small"
        chain = [model.decode_level(k) for k in range(model.n_levels)]
        t = json.loads(subprocess.run([BINARY, data, out, which, str(repeats)], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])
        fill, sample, new = np.array(t["ms_with_fill"]), np.array(t["ms_sample_only"]), demo["new_tiles"]
        label = which if which != "small" else "small%d" % meta["hidden"]["small"]
        rec = {"method": "ours", "codec": "A-mip", "name": "p15_3_demo_%s_%s" % (label, move), "material": material_tag(meta["material"]),
               "resolution": meta["size"], "device": "Metal, " + t["device"], "folder": folder, "move": move, "repeats": repeats,
               "mip": "full chain, texel cache prototype: fill pass + sampling pass per frame, %dx%d, 61 frames at 60 fps" % (W, H),
               "new_tiles_per_frame": new, "gpu_ms_per_frame_with_fill": t["ms_with_fill"], "gpu_ms_per_frame_sampling_only": t["ms_sample_only"],
               "first_frame_ms": float(fill[0]), "first_frame_tiles": new[0], "moving_ms_mean": float(fill[1:].mean()), "moving_ms_max": float(fill[1:].max()),
               "sampling_only_ms_mean": float(sample.mean()), "tiles_after_one_second": int(sum(new)),
               "cache_bytes_used": int(sum(new)) * (TILE + 2) ** 2 * 8, "check": {}}
        for name, f in (("first", 0), ("last", FPS)):
            look = np.fromfile(os.path.join(out, "look_%03d.f32" % f), "<f4").reshape(H, W, 4).astype(np.float64)
            u, v, lod, hit = look[..., 0], look[..., 1], look[..., 2], look[..., 3] > 0.5
            py = np.round(trilinear(chain, u, v, lod)[0])
            shader = np.fromfile(os.path.join(out, "shader_%s_%s.u8" % (which, name)), np.uint8).reshape(H, W, 8)
            diff = np.abs(shader.astype(np.int16) - py.astype(np.int16))[hit]
            target = trilinear(ref, u, v, lod)[0]
            rec["check"][name] = {"view_psnr_all": rp.psnr(target, shader, hit), "python_view_psnr_all": rp.psnr(target, py, hit),
                                  "share_within_1_of_python": float((diff <= 1).mean()), "max_diff_to_python": int(diff.max())}
        rec["run_id"] = log_run(rec)
        c = rec["check"]["last"]
        print("%s %-26s first frame %.2f ms (%d tiles); moving: mean %.3f ms, most %.3f ms; sampling alone %.3f ms; last frame %.2f dB "
              "(Python %.2f), %.3f%% within 1 step, largest difference %d" % (
                  rec["run_id"], rec["name"], rec["first_frame_ms"], new[0], rec["moving_ms_mean"], rec["moving_ms_max"],
                  rec["sampling_only_ms_mean"], c["view_psnr_all"], c["python_view_psnr_all"], 100 * c["share_within_1_of_python"],
                  c["max_diff_to_python"]), flush=True)


def loop(folder, move, budget, capacity, repeats, eight=None):
    """eight: None, or {"big": [8 decoded chains], "small": [...]} to run all eight materials in one view (P15.5)."""
    import chain_shader_bench
    folders = ["out/%s_Amip2c32_d2_4.57bpp" % m for m in EIGHT] if eight else [folder]
    folder = folders[0]
    data, out = os.path.join(folder, "shader"), "out/cache_demo/" + move
    subprocess.run(["swiftc", "-O", "shader/cache_demo.swift", "-o", BINARY], check=True)
    if "cache" not in json.load(open(os.path.join(data, "meta.json"))):
        chain_shader_bench.export_cache(folder)            # the full cache: the image every frame is compared with
    meta = json.load(open(os.path.join(data, "meta.json")))
    for which in ("big", "small"):
        t = json.loads(subprocess.run([BINARY, ",".join(os.path.join(f, "shader") for f in folders), out, which, str(repeats), "loop", str(budget), str(capacity)],
                                      check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])
        gpu, cpu, differs, psnr = (np.array(t[k]) for k in ("gpu_ms", "cpu_ms", "share_differs", "psnr_vs_complete"))
        moving = slice(FPS // 2 + 1, FPS + 1)              # the second half of the move: the cold start is over
        done = [f for f in range(len(differs)) if differs[f] <= 0.001]
        label = which if which != "small" else "small%d" % meta["hidden"]["small"]
        rec = {"method": "ours", "codec": "A-mip", "name": "p15_%s_%s_%s_b%d" % ("5_loop8" if eight else "4_loop", label, move, budget),
               "material": "eight materials in one view" if eight else material_tag(meta["material"]), "materials_in_view": len(folders),
               "resolution": meta["size"], "device": "Metal, " + t["device"], "folder": folder, "move": move, "repeats": repeats,
               "mip": "full chain, texel cache loop: feedback at 1/8 resolution, one frame of delay, budget, LRU eviction, fallback; %dx%d" % (W, H),
               "budget_tiles_per_frame": budget, "capacity_tiles": capacity, "capacity_bytes": capacity * (TILE + 2) ** 2 * 8,
               "frames_of_move": FPS + 1, "frames_of_hold": t["hold"], **{k: t[k] for k in ("gpu_ms", "cpu_ms", "decoded", "backlog", "evicted", "psnr_vs_complete", "share_differs")},
               "cold_start_complete_at_frame": done[0] if done else None, "first_frame_psnr_vs_complete": float(psnr[0]),
               "cold_start_gpu_ms_mean": float(gpu[1:FPS // 2 + 1].mean()), "moving_gpu_ms_mean": float(gpu[moving].mean()), "moving_gpu_ms_max": float(gpu[moving].max()),
               "all_frames_gpu_ms_max": float(gpu.max()), "moving_cpu_ms_mean": float(cpu[moving].mean()), "moving_cpu_ms_max": float(cpu[moving].max()),
               "moving_share_differs_max": float(differs[moving].max()), "moving_psnr_median": float(np.median(psnr[moving])),
               "moving_decoded_mean": float(np.mean(t["decoded"][moving])), "evicted_total": int(sum(t["evicted"])),
               "hold_gpu_ms": float(gpu[-10:].mean()), "hold_share_differs_last": float(differs[-1]), "hold_psnr_last": float(psnr[-1])}
        if eight:                                           # the last frame against Python: every pixel from its own material's chain
            look = np.fromfile(os.path.join(out, "look_%03d.f32" % FPS), "<f4").reshape(H, W, 4).astype(np.float64)
            u, v, lod, hit = look[..., 0], look[..., 1], look[..., 2], look[..., 3] > 0.5
            material = (np.floor(u / SIZE).astype(np.int64) + 3 * np.floor(v / SIZE).astype(np.int64)) & 7
            py = np.zeros((H, W, 8))
            for m, chain in enumerate(eight[which]):
                py[material == m] = trilinear(chain, u, v, lod)[0][material == m]
            shader = np.fromfile(os.path.join(out, "shader_%s_loop_last.u8" % which), np.uint8).reshape(H, W, 8)
            diff = np.abs(shader.astype(np.int16) - np.round(py).astype(np.int16))[hit]
            rec["last_frame_share_within_1_of_python"] = float((diff <= 1).mean())
            rec["last_frame_max_diff_to_python"] = int(diff.max())
            rec["pixels_per_material"] = [int(((material == m) & hit).sum()) for m in range(8)]
            rec["file_bytes_of_the_eight_materials"] = int(sum(os.path.getsize(os.path.join(f, n)) for f in folders for n in os.listdir(f)
                                                               if n in ("latents.bin", "weights.bin", "weights_small.bin")))
        rec["run_id"] = log_run(rec)
        print("%s %-30s cold start complete at frame %s; moving: GPU %.3f ms mean, %.3f most (any frame %.3f), CPU %.3f ms, %.1f tiles per frame, "
              "at most %.2f%% of pixels not final, %.1f dB; %d evictions; holding: %.3f ms, %.3f%% not final" % (
                  rec["run_id"], rec["name"], rec["cold_start_complete_at_frame"], rec["moving_gpu_ms_mean"], rec["moving_gpu_ms_max"],
                  rec["all_frames_gpu_ms_max"], rec["moving_cpu_ms_mean"], rec["moving_decoded_mean"], 100 * rec["moving_share_differs_max"],
                  rec["moving_psnr_median"], rec["evicted_total"], rec["hold_gpu_ms"], 100 * rec["hold_share_differs_last"]), flush=True)
        if eight:
            print("      last frame against Python: %.3f%% of values within 1 step, largest difference %d; pixels per material %s" % (
                100 * rec["last_frame_share_within_1_of_python"], rec["last_frame_max_diff_to_python"], rec["pixels_per_material"]), flush=True)


def eight(budget, capacity, repeats):
    """P15.5: decode the eight chains once in Python (for the check), then run the loop on all three moves."""
    chains = {"big": [], "small": []}
    for m in EIGHT:
        model = mip_container.load("out/%s_Amip2c32_d2_4.57bpp" % m)
        for which in ("big", "small"):
            model.use_aux = which == "small"
            chains[which].append([model.decode_level(k) for k in range(model.n_levels)])
    for move in MOVES:
        loop(None, move, budget, capacity, repeats, eight=chains)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2])
    elif sys.argv[1] == "eight":
        arg = lambda i, d: int(sys.argv[i]) if len(sys.argv) > i else d  # noqa: E731
        eight(arg(2, 32), arg(3, 628), arg(4, 5))
    elif sys.argv[1] == "loop":
        arg = lambda i, d: int(sys.argv[i]) if len(sys.argv) > i else d  # noqa: E731
        loop(sys.argv[2], sys.argv[3], arg(4, 32), arg(5, 628), arg(6, 5))
    else:
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 5)
