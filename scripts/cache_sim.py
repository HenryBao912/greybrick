"""P15.3: what a texel cache (纹素缓存) would have to hold and decode. Geometry only: no texture is read here.

Usage: scripts/cache_sim.py
The 1920x1080 ground-plane view of scripts/render_plane.py at 60 frames per second, three camera moves of one second each:
  walk   forward at 1.4 m/s      run   forward at 6 m/s      turn   on the spot at 90 degrees per second
(the camera is taken to be 1.7 m above the plane, which makes one texel 3.3 mm wide).
Per frame, every texel a trilinear lookup touches (4 on each of the two nearest levels) is collected into tiles of
64x64 texels per level. Counted twice:
  no repeat   every tile of the plane is its own tile: the general case, where nothing in view shares texels
  one 2048    the plane repeats one 2048 material (what the view actually shows): tiles wrap, so far fewer are distinct
Reported per move: tiles needed per frame, the tiles needed over the whole second (a cache that evicts nothing for one
second), and tiles that are new in a frame, which is the decode work of that frame. P15.3c: the same with a cache of
fixed size that evicts the tile used longest ago (LRU); a tile that was evicted and is needed again is decoded again. Decode time per texel comes from the
measured shader runs (one decode per pixel, 16-bit floats, wall scene: results/runs.jsonl, names p14_3_shader_*).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_plane as rp  # noqa: E402
from ntc.run import log_run  # noqa: E402

W, H, SIZE, TILE, FPS, N_LEVELS = 1920, 1080, 2048, 64, 60, 12
CAMERA_HEIGHT_M, WORLD_TILE = 1.7, 4.0                     # metres; world units covered by one copy of the texture
TEXELS_PER_M = SIZE / WORLD_TILE / CAMERA_HEIGHT_M         # the camera height is 1 world unit in render_plane.py
MOVES = {"walk": (1.4, 0.0), "run": (6.0, 0.0), "turn": (0.0, 90.0)}       # metres per second forward, degrees per second
STORED = (TILE + 2) ** 2 * 8                               # bytes of one cached tile: a 1-texel border, 8 channels of 8 bits
CAPACITIES = (1.25, 1.5, 2.0)                              # fixed cache sizes, as multiples of the tiles one frame needs


def lru(frames, capacity):
    """Decodes per frame with a cache of `capacity` tiles that evicts the least recently used one. frames: key arrays."""
    last_used, decodes = {}, []
    for f, tiles in enumerate(frames):
        keys = tiles.tolist()
        decodes.append(sum(1 for k in keys if k not in last_used))
        for k in keys:
            last_used[k] = f
        if len(last_used) > capacity:                       # drop the oldest; tiles of this frame are the newest, so they stay
            for k, _ in sorted(last_used.items(), key=lambda kv: kv[1])[:len(last_used) - int(capacity)]:
                del last_used[k]
    return decodes


def tiles_of_frame(u, v, lod, hit, wrap):
    """The set of (level, tile x, tile y) a trilinear lookup of this frame touches, as packed integers."""
    lod = np.clip(lod[hit], 0, N_LEVELS - 1)
    u, v = u[hit], v[hit]
    lo = np.floor(lod).astype(np.int64)
    keys = []
    for k in (lo, np.minimum(lo + 1, N_LEVELS - 1)):
        x0 = np.floor(u / 2.0 ** k - 0.5).astype(np.int64)
        y0 = np.floor(v / 2.0 ** k - 0.5).astype(np.int64)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x, y = x0 + dx, y0 + dy
            if dx or dy:                                    # the other three texels matter only when they cross into another tile
                m = ((x0 % TILE == TILE - 1) if dx else True) & ((y0 % TILE == TILE - 1) if dy else True)
                x, y, kk = x[m], y[m], k[m]
            else:
                kk = k
            tx, ty = x // TILE, y // TILE
            if wrap:                                        # one repeating 2048 material: a level has (size / 64)^2 tiles, at least 1
                n = np.maximum((SIZE >> kk) // TILE, 1)
                tx, ty = tx % n, ty % n
            keys.append(np.unique((kk << 48) + ((tx + (1 << 22)) << 24) + (ty + (1 << 22))))
    return np.unique(np.concatenate(keys))


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    last = lambda name: [r for r in runs if r["name"] == name][-1]  # noqa: E731
    timing = {label: last("p14_3_shader_%s_wall_stochastic" % label) for label in ("big", "small32", "small16")}
    ns = {label: r["gpu_ms_per_frame"] * 1e6 / r["pixels_per_frame"] for label, r in timing.items()}     # one decode per pixel
    rp.W, rp.H, rp.PITCH_DEG = W, H, 25.0
    u0, v0, lod, hit = rp.plane_lookup(SIZE, WORLD_TILE)
    pixels = int(hit.sum())
    rec = {"method": "ours", "codec": "A-mip", "name": "p15_3_cache_sim", "material": "none (geometry only)", "resolution": SIZE,
           "mip": "full chain, texel cache simulation, plane view at %dx%d, %d fps" % (W, H, FPS), "tile": TILE,
           "pixels_showing_the_plane": pixels, "bytes_per_cached_tile": STORED, "texels_per_metre": TEXELS_PER_M,
           "decode_ns_per_texel": ns, "decode_timing_runs": {label: r["run_id"] for label, r in timing.items()}, "moves": {}}
    for move, (speed, turn) in MOVES.items():
        out = {}
        for wrap in (False, True):
            seen, needed, new, frames = None, [], [], []
            for f in range(FPS + 1):                        # frame 0 fills the cache; frames 1 to 60 are one second of the move
                yaw = np.radians(turn) * f / FPS
                u = u0 * np.cos(yaw) - v0 * np.sin(yaw)
                v = u0 * np.sin(yaw) + v0 * np.cos(yaw) + speed * TEXELS_PER_M * f / FPS
                t = tiles_of_frame(u, v, lod, hit, wrap)
                frames.append(t)
                needed.append(len(t))
                new.append(len(t) if seen is None else int((~np.isin(t, seen)).sum()))
                seen = t if seen is None else np.union1d(seen, t)
            out["one_2048" if wrap else "no_repeat"] = {
                "tiles_needed_first_frame": needed[0], "tiles_needed_per_frame_mean": float(np.mean(needed)),
                "tiles_after_one_second": int(len(seen)), "new_tiles_per_frame_mean": float(np.mean(new[1:])),
                "new_tiles_per_frame_max": int(max(new[1:])),
                "lru": {str(c): {"capacity_tiles": int(c * needed[0]), "decodes_per_frame_mean": float(np.mean(d[1:])), "decodes_per_frame_max": int(max(d[1:]))}
                        for c in CAPACITIES for d in [lru(frames, c * needed[0])]}}
        rec["moves"][move] = out
        a = out["no_repeat"]
        print("%-5s no repeat: %d tiles in the first frame (%.2f texels per pixel), %d after one second (%.1f MB), new per frame mean %.1f max %d" % (
            move, a["tiles_needed_first_frame"], a["tiles_needed_first_frame"] * TILE ** 2 / pixels, a["tiles_after_one_second"],
            a["tiles_after_one_second"] * STORED / 2 ** 20, a["new_tiles_per_frame_mean"], a["new_tiles_per_frame_max"]), flush=True)
        print("      fixed cache with LRU eviction (no repeat): " + "; ".join("%.2fx one frame = %.1f MB: mean %.1f most %d decodes per frame" % (
            float(c), v["capacity_tiles"] * STORED / 2 ** 20, v["decodes_per_frame_mean"], v["decodes_per_frame_max"]) for c, v in a["lru"].items()))
        b = out["one_2048"]
        print("      one 2048 material: %d tiles in the first frame, %d after one second (%.1f MB), new per frame mean %.1f max %d" % (
            b["tiles_needed_first_frame"], b["tiles_after_one_second"], b["tiles_after_one_second"] * STORED / 2 ** 20,
            b["new_tiles_per_frame_mean"], b["new_tiles_per_frame_max"]))
    rec["run_id"] = log_run(rec)
    print(rec["run_id"], "decode time per texel (ns):", {k: round(val, 3) for k, val in ns.items()})


if __name__ == "__main__":
    main()
