"""P15.3: the table for the texel cache mode (纹素缓存): cost per frame and memory, from measured records.

Usage: scripts/texel_cache_report.py
Reads: the working prototype on three camera moves (p15_3_demo_*, shader/cache_demo.swift), the cache sampling pass and
ASTC timed in the shader (p15_3_shader_*), the decode time per texel (p14_3_shader_*), the camera-move simulation
(p15_3_cache_sim), the headline chain files and the -exhaustive ASTC of equal level-0 quality.
The memory part is arithmetic on those measured numbers, not a measurement in an engine. It logs one record with the
arithmetic so the numbers in the documents trace to a run. Writes results/figures/texel_cache_table.md.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.run import log_run  # noqa: E402

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054", "woodfloor051": "acg_woodfloor051",
        "fabric061": "acg_fabric061", "rock035": "acg_rock035", "bark012": "acg_bark012", "standin2k": "standin_bricks"}
SIZE, MB = 2048, 2.0 ** 20
COUNTS = (8, 16, 32, 64, 128, 256)
DECODERS = (("big", "64,64"), ("small32", "32,32"), ("small16", "16,16"))
DEMO = (("big", "64,64", "out/hutong_wall_Amip2c32_d2_4.57bpp"), ("small32", "32,32", "out/hutong_wall_Amip2c32_d2_4.57bpp"),
        ("small16", "16,16", "out/hutong_wall_Amip2_4.57bpp"))          # which file each decoder of the prototype comes from


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    last = lambda name: [r for r in runs if r["name"] == name][-1]  # noqa: E731
    sim = last("p15_3_cache_sim")
    ns, tile_texels, stored = sim["decode_ns_per_texel"], sim["tile"] ** 2, sim["bytes_per_cached_tile"]
    shader = {(w, s): last("p15_3_shader_%s_%s" % (w, s)) for w in ("cache_big", "astc") for s in ("plane", "wall")}
    headline = {r["material"]: r for r in json.load(open("results/headline_report.json"))["rows"]}
    ours_bytes = [last("p12_6_chain_%s_d2" % k)["bytes"] for k in KEYS]
    astc_bytes = [headline[m]["astc_bpp_e"][0] * SIZE ** 2 / 8 for m in KEYS.values()]      # seed 0: ASTC -exhaustive of equal level-0 quality
    ours_mb, astc_mb = sum(ours_bytes) / len(ours_bytes) / MB, sum(astc_bytes) / len(astc_bytes) / MB
    demo = lambda label, move, folder: [r for r in runs if r["name"] == "p15_3_demo_%s_%s" % (label, move) and r["folder"] == folder][-1]  # noqa: E731
    out = ["# The texel cache mode: decode each needed texel once into an ordinary texture, let the hardware filter it", "",
           "No decoder runs per pixel. Quality is our decoded chain under hardware trilinear filtering: the filtered-view column of `results/figures/headline_table.md`.",
           "Timings: Metal on the laptop GPU (Apple M5 Pro), 1920x1080, hutong wall (downsampled from an 8K source), idle machine. A phone is slower.", "",
           "## 1. The sampling pass (every frame)", "",
           "| scene | texel cache: 2 page-table reads and 4 bilinear samples per pixel (run) | ASTC: 3 hardware trilinear samples (run) | within 1 step of the Python trilinear view |",
           "|---|---|---|---|"]
    for scene in ("plane", "wall"):
        c, a = shader[("cache_big", scene)], shader[("astc", scene)]
        out.append("| %s | %.2f ms (%s) | %.2f ms (%s) | %.2f%% of values |" % (
            scene, c["gpu_ms_per_frame"], c["run_id"], a["gpu_ms_per_frame"], a["run_id"], 100 * c["share_within_1_of_python"]))
    out += ["", "## 1b. The working prototype: fill pass and sampling pass every frame, from an empty cache, one second of each camera move", "",
            "`shader/cache_demo.swift`, 61 frames at 60 frames per second, the view repeating one 2048 material. GPU time of the whole frame, median of the repeats.",
            "Which tiles a frame needs is computed on the CPU from the camera; a real engine would use a feedback pass (not in this section; section 1c has one).", "",
            "| move | decoder | first frame, empty cache (tiles) | frames while moving: mean, slowest | sampling alone | new tiles per frame: mean, most | cache used after one second | last frame within 1 step of the Python view (run) |",
            "|" + "---|" * 8]
    for move in sim["moves"]:
        for label, name, folder in DEMO:
            d = demo(label, move, folder)
            new = d["new_tiles_per_frame"][1:]
            out.append("| %s | %s | %.1f ms (%d) | %.2f ms, %.2f ms | %.2f ms | %.1f, %d | %.1f MB | %.3f%% (%s) |" % (
                move, name, d["first_frame_ms"], d["first_frame_tiles"], d["moving_ms_mean"], d["moving_ms_max"], d["sampling_only_ms_mean"],
                sum(new) / len(new), max(new), d["cache_bytes_used"] / MB, 100 * d["check"]["last"]["share_within_1_of_python"], d["run_id"]))
    loop = lambda label, move, folder, budget: ([r for r in runs if r["name"] == "p15_4_loop_%s_%s_b%d" % (label, move, budget) and r["folder"] == folder] or [None])[-1]  # noqa: E731
    if loop("big", "walk", DEMO[0][2], 32):
        out += ["", "## 1c. The self-contained loop (P15.4): feedback pass, one frame of delay, a decode budget, a fixed cache with eviction, fallback to a coarser level", "",
                "The same program, mode `loop`. A 240x135 feedback pass says which tiles are wanted; they are decoded one frame later, at most the budget per frame, coarser levels first;",
                "the cache holds 628 tiles (21 MB) plus the always-present small levels; a pixel whose tile is missing shows the next coarser level. 61 frames of the move from an empty cache, then 30 frames holding still.",
                "\"Not final\" = pixels that differ by more than 1 step of 255 from the image with every tile present. \"While moving\" = the second half of the move, after the cold start.", "",
                "| move | decoder | budget, tiles per frame | cold start: complete at frame | while moving: GPU time mean, slowest | slowest frame of the whole run | CPU time per frame (feedback and tile choice) | tiles decoded per frame | pixels not final, worst frame | tiles evicted | holding still: GPU time, pixels not final (run) |",
                "|" + "---|" * 11]
        rows = [(move, label, name, folder, 32) for move in sim["moves"] for label, name, folder in DEMO] + [("run", "big", "64,64", DEMO[0][2], b) for b in (16, 64)]
        for move, label, name, folder, budget in rows:
            d = loop(label, move, folder, budget)
            if d:
                out.append("| %s | %s | %d | %s | %.2f ms, %.2f ms | %.2f ms | %.2f ms | %.1f | %.2f%% | %d | %.2f ms, %.3f%% (%s) |" % (
                    move, name, budget, d["cold_start_complete_at_frame"], d["moving_gpu_ms_mean"], d["moving_gpu_ms_max"], d["all_frames_gpu_ms_max"],
                    d["moving_cpu_ms_mean"], d["moving_decoded_mean"], 100 * d["moving_share_differs_max"], d["evicted_total"], d["hold_gpu_ms"],
                    100 * d["hold_share_differs_last"], d["run_id"]))
    eight = lambda label, move: ([r for r in runs if r["name"] == "p15_5_loop8_%s_%s_b32" % (label, move)] or [None])[-1]  # noqa: E731
    if eight("big", "walk"):
        e0 = eight("big", "walk")
        out += ["", "## 1d. Eight materials in one view, one cache (P15.5)", "",
                "Each 2048x2048 repeat of the plane shows one of the eight materials (the tool's default two-decoder files). All eight sets of latents are in GPU memory (%.1f MB of files) and share the one cache of 628 tiles (21 MB)." % (
                    e0["file_bytes_of_the_eight_materials"] / MB),
                "The loop of section 1c, budget 32 tiles per frame. The last frame is also checked against Python, each pixel from its own material's decoded chain.", "",
                "| move | decoder | cold start: complete at frame | while moving: GPU time mean, slowest | one material (section 1c) | CPU time per frame | tiles decoded per frame | pixels not final, worst frame | tiles evicted | holding still: GPU time, pixels not final | last frame within 1 step of Python (run) |",
                "|" + "---|" * 11]
        for move in sim["moves"]:
            for label, name, folder in DEMO[:2]:
                d, one = eight(label, move), loop(label, move, folder, 32)
                out.append("| %s | %s | %s | %.2f ms, %.2f ms | %.2f ms, %.2f ms | %.2f ms | %.1f | %.2f%% | %d | %.2f ms, %.3f%% | %.3f%% of values (%s) |" % (
                    move, name, d["cold_start_complete_at_frame"], d["moving_gpu_ms_mean"], d["moving_gpu_ms_max"], one["moving_gpu_ms_mean"], one["moving_gpu_ms_max"],
                    d["moving_cpu_ms_mean"], d["moving_decoded_mean"], 100 * d["moving_share_differs_max"], d["evicted_total"], d["hold_gpu_ms"],
                    100 * d["hold_share_differs_last"], 100 * d["last_frame_share_within_1_of_python"], d["run_id"]))
    out += ["", "## 2. Filling the cache (only when new texels come into view)", "",
            "Decode time per texel, one decode per pixel in the shader, 16-bit floats (runs %s): %s." % (
                ", ".join(sim["decode_timing_runs"].values()), ", ".join("%s %.2f ns" % (name, ns[label]) for label, name in DECODERS)),
            "One tile of 64x64 texels: %s." % ", ".join("%s %.1f microseconds" % (name, ns[label] * tile_texels / 1000) for label, name in DECODERS),
            "", "The plane view at 1920x1080, 60 frames per second, one second of each camera move (simulation %s; geometry only):" % sim["run_id"], "",
            "| move | tiles needed in a frame (texels per pixel) | new tiles per frame: mean, most | decode per frame, 64,64: mean, most | the same with 16,16 | first frame from an empty cache: 64,64; 16,16 | cache after one second, nothing evicted |",
            "|" + "---|" * 7]
    arithmetic = {"per_frame_ms": {}}
    for move, both in sim["moves"].items():
        m = both["no_repeat"]
        per_tile = {label: ns[label] * tile_texels / 1e6 for label, _ in DECODERS}                          # ms per tile
        arithmetic["per_frame_ms"][move] = {label: {"mean": m["new_tiles_per_frame_mean"] * per_tile[label],
                                                    "max": m["new_tiles_per_frame_max"] * per_tile[label],
                                                    "first_frame": m["tiles_needed_first_frame"] * per_tile[label]} for label, _ in DECODERS}
        t = arithmetic["per_frame_ms"][move]
        out.append("| %s | %d (%.2f) | %.1f, %d | %.2f ms, %.2f ms | %.3f ms, %.3f ms | %.1f ms; %.1f ms | %d tiles, %.1f MB |" % (
            move, m["tiles_needed_first_frame"], m["tiles_needed_first_frame"] * tile_texels / sim["pixels_showing_the_plane"],
            m["new_tiles_per_frame_mean"], m["new_tiles_per_frame_max"], t["big"]["mean"], t["big"]["max"], t["small16"]["mean"], t["small16"]["max"],
            t["big"]["first_frame"], t["small16"]["first_frame"], m["tiles_after_one_second"], m["tiles_after_one_second"] * stored / MB))
    one_frame = sim["moves"]["walk"]["no_repeat"]["tiles_needed_first_frame"] * stored / MB
    # P15.3c: a fixed cache of 1.25 times one frame with least-recently-used eviction; its extra decode work per move.
    fixed = {move: m["no_repeat"]["lru"]["1.25"] for move, m in sim["moves"].items()}
    first = fixed["walk"]["capacity_tiles"] * stored / MB
    extra = max(fixed[move]["decodes_per_frame_mean"] / sim["moves"][move]["no_repeat"]["new_tiles_per_frame_mean"] - 1 for move in fixed)
    worst = max(m["no_repeat"]["tiles_after_one_second"] for m in sim["moves"].values()) * stored / MB
    out += ["", "Counted with nothing repeating in view (the general case). A cached tile is 66x66 texels x 8 bytes = %d bytes." % stored, "",
            "## 3. Memory, as arithmetic on the measured sizes (not measured in an engine)", "",
            "One 2048 material, mean of the eight: our chain file %.2f MB; the ASTC chain of equal level-0 quality (-exhaustive) %.2f MB." % (ours_mb, astc_mb),
            "The cache at 1080p: %.1f MB for the tiles of one frame. A fixed cache of 1.25 times that, %.1f MB, with least-recently-used eviction needs at most %.0f%% more decodes than a cache that never evicts (simulation, three moves). Never evicting for one second of the fastest move: %.1f MB." % (
                one_frame, first, 100 * extra, worst), "",
            "| materials loaded | ASTC, all in memory | ours: files + the fixed %.0f MB cache | ratio | ours: files + the %.0f MB cache | ratio |" % (first, worst), "|" + "---|" * 6]
    arithmetic["memory"] = {}
    for n in COUNTS:
        a, small, large = n * astc_mb, n * ours_mb + first, n * ours_mb + worst
        arithmetic["memory"][str(n)] = {"astc_mb": a, "ours_small_cache_mb": small, "ours_large_cache_mb": large}
        out.append("| %d | %.0f MB | %.0f MB | %.2fx | %.0f MB | %.2fx |" % (n, a, small, a / small, large, a / large))
    # The same question the other way round: give ASTC our whole runtime memory, cache included, and compare level 0.
    mixes = json.load(open("results/astc_exhaustive_mixes.json"))
    level0 = [last("p12_6_chain_%s_d2" % k)["psnr_all"] for k in KEYS]
    med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
    out += ["", "The other way round: ASTC gets all of our runtime memory, the cache included, spread over the same materials (its best -exhaustive mix within that chain memory, by the headline's rule). Level 0, ours over ASTC, eight materials:", "",
            "| materials loaded | chain bpp ASTC may use (ours: %.2f) | ours over ASTC on level 0: range, median | materials where ours is above |" % (8 * ours_bytes[0] / SIZE ** 2), "|---|---|---|---|"]
    arithmetic["equal_runtime_memory"] = {}
    for n in COUNTS + (10 ** 9,):
        gains, budgets = [], []
        for m, b, q in zip(KEYS.values(), ours_bytes, level0):
            budget = (b + first * MB / n) * 8 / SIZE ** 2
            fits = [x for x in mixes[m] if x["bpp"] <= budget * 1.01 * 0.75]     # the headline's rule: mip-0 bpp at most 3/4 of the chain budget
            gains.append(q - max(fits, key=lambda x: x["psnr"][0])["psnr"][0])
            budgets.append(budget)
        arithmetic["equal_runtime_memory"]["no cache" if n > 10 ** 6 else str(n)] = {"gain_min": min(gains), "gain_max": max(gains), "gain_median": med(gains), "above": sum(g > 0 for g in gains)}
        out.append("| %s | %.2f | %+.2f to %+.2f dB, %+.2f | %d of 8 |" % (
            "no cache (the headline's comparison, seed 0)" if n > 10 ** 6 else n, budgets[0], min(gains), max(gains), med(gains), sum(g > 0 for g in gains)))
    even = (first / (astc_mb - ours_mb), worst / (astc_mb - ours_mb))
    needed = sim["moves"]["walk"]["no_repeat"]["tiles_needed_first_frame"] * tile_texels
    astc_mip0_bpp = sum(headline[m]["astc_bpp_e"][0] for m in KEYS.values()) / len(KEYS) * 0.75    # a chain is 4/3 of level 0
    stream = needed * astc_mip0_bpp / 8 / MB
    arithmetic.update({"ours_file_mb": ours_mb, "astc_chain_mb": astc_mb, "cache_one_frame_mb": one_frame, "cache_fixed_lru_mb": first, "cache_fixed_lru_extra_decodes": extra, "cache_large_mb": worst,
                       "break_even_materials": even, "astc_streamed_view_mb": stream})
    out += ["", "Break-even: the cache pays for itself above %.0f materials (the fixed cache) or %.0f materials (the larger cache)." % even,
            "With many materials the ratio approaches %.2fx, the ratio of the files alone." % (astc_mb / ours_mb), "",
            "Against an engine that already streams only the ASTC tiles in view: those tiles are about %.1f MB for the same frame (%.2f texels per pixel at %.1f bits per texel), against %.1f MB for our cached tiles. There the cache costs more runtime memory than ASTC; what remains is the smaller download." % (
                stream, needed / sim["pixels_showing_the_plane"], astc_mip0_bpp, one_frame)]
    rec = {"method": "ours", "codec": "A-mip", "name": "p15_3_cache_arithmetic", "material": "mean of eight", "resolution": SIZE,
           "mip": "full chain, texel cache mode, arithmetic on measured records", "from_runs": {"simulation": sim["run_id"],
           "sampling": {"%s_%s" % k: v["run_id"] for k, v in shader.items()}}, "arithmetic": arithmetic}
    rec["run_id"] = log_run(rec)
    out += ["", "The arithmetic of sections 2 and 3 is logged as %s." % rec["run_id"]]
    open("results/figures/texel_cache_table.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
