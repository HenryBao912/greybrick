"""P43, the cost part: what a v3c file saves with level 0 only, and what a far tile then costs. Arithmetic only.

Usage, from anywhere:  .venv/bin/python scripts/p43_cost.py
Reads files and records that exist: out/p36c_*_v3c (header.json and file sizes), the records of results/runs*.jsonl, the
Basis records, results/avif_report.json. It decodes no texture, trains nothing, encodes nothing and uses no GPU.
It writes results/p43_cost.json and results/figures/far_tile_cost_table.md, and nothing else.
"Level 0 only" = the first grid of each layer and the near decoder. Levels 0 and 1 share these grids.
Times are texel counts times the measured time per texel of P34 and P38. MB = 10^6 bytes, as in docs/engine-summary.md.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "experiments")]

import basis_report                                                   # noqa: E402
import cache_sim                                                      # noqa: E402
import p37_transcode as p37                                           # noqa: E402
from avif_report import LEVEL0_ONLY, SC                               # noqa: E402
from ntc.mip_layers import LayeredMipCodec                            # noqa: E402

SIZE, TILE_SIDE, MB, TEXEL_BYTES = 2048, 66, 1e6, 8
CACHED_TILE = TILE_SIDE ** 2 * TEXEL_BYTES                            # 34,848 bytes, as cache_sim.STORED
ALWAYS_FROM, N_LEVELS = 5, 12                                         # levels 5 and up are always in the cache, a tile each
ALWAYS_BYTES = (N_LEVELS - ALWAYS_FROM) * CACHED_TILE                 # 7 slots per material (docs/unity-demo.md)
CACHES, COUNTS = (628, 2512), (8, 16, 32, 64)
WHOLE = {"v3c": 2449472, "v3sc": 2442992}
BASIS_MEDIAN = "2.0929"                                               # P37 and P39, whole chains, eight materials
BUDGET_MS = 1000.0 / 120
DEVICES = ("M5 Pro", "iPhone 17 Pro Max")
TIMING = {"M5 Pro": ("results/runs.jsonl", "p34_shader_%s_%s_full0_half", "cd", {"v3c": "11.27", "v3sc": "6.81"}),
          "iPhone 17 Pro Max": ("results/runs.jsonl", "p38_phone_chain_%s_%s_full0_half", "ab", {"v3c": "51.87", "v3sc": "31.12"})}
JSON_OUT, TABLE_OUT = "results/p43_cost.json", "results/figures/far_tile_cost_table.md"
NAMES = dict(p37.NAMES)


def lines(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def med(v):
    s = sorted(v)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2.0


def table(head, rows):
    row = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"  # noqa: E731
    return [row(head), "|" + "---|" * len(head)] + [row(r) for r in rows] + [""]


# ---- pure arithmetic (tests/test_p43_cost.py) --------------------------------------------------------------------------
def parts_of(cfg, size):
    """Bytes of each grid pair of each layer, and of each decoder (FP16 weights). Pairs are not byte aligned in the file."""
    model = LayeredMipCodec(cfg, size)
    pairs = []
    for i, (layer, segments) in enumerate(zip(model.layers, model.segments)):
        goff = getattr(model, "goff%d" % i).tolist() + [int(model.tables[i].shape[0])]
        pairs.append([sum(max(0, min(b, goff[j + 1]) - max(a, goff[j])) * layer["ch"] * bits for a, b, bits in segments) / 8
                      for j in range(len(goff) - 1)])
    near = 2 * sum(p.numel() for p in model.mlp.parameters())
    far = 2 * sum(p.numel() for p in model.mlp_far.parameters()) if model.mlp_far is not None else 0
    return {"pairs": pairs, "near": near, "far": far}


def kept_bytes(parts, top):
    """The file with the grid pairs 0..top. top 0: level 0 only, so no far decoder."""
    latents = sum(sum(layer[:top + 1]) for layer in parts["pairs"])
    return int(np.ceil(latents)) + parts["near"] + (parts["far"] if top else 0)


def tile_decodes(level, source, side=TILE_SIDE, size=SIZE):
    """Texels of `source` that are decoded for one side x side tile of `level` (border included), by 2x2 boxes."""
    return min(side << (level - source), size >> source) ** 2


def resident_bytes(first, stop=N_LEVELS, size=SIZE):
    """The levels first .. stop-1 kept as plain texels of 8 bytes."""
    return sum(TEXEL_BYTES * max(1, size >> k) ** 2 for k in range(first, stop))


def material_bytes(file_bytes, r=None):
    """GPU bytes of one material: the file part, the 7 cache slots of levels 5 and up, and levels r..4 as plain texels."""
    return file_bytes + ALWAYS_BYTES + (resident_bytes(r, ALWAYS_FROM) if r else 0)


def by_level(keys):
    """Count of the tiles of tiles_of_frame at each level."""
    return np.bincount((keys >> 48).astype(np.int64), minlength=N_LEVELS)


def lru_keys(frames, capacity):
    """cache_sim.lru, but it returns the keys that each frame decodes (lru gives counts only). Checked against lru."""
    last_used, out = {}, []
    for f, tiles in enumerate(frames):
        keys = tiles.tolist()
        out.append(np.array([k for k in keys if k not in last_used], np.int64))
        for k in keys:
            last_used[k] = f
        if len(last_used) > capacity:
            for k, _ in sorted(last_used.items(), key=lambda kv: kv[1])[:len(last_used) - int(capacity)]:
                del last_used[k]
    return out


# ---- 1. file size ------------------------------------------------------------------------------------------------------
def section_size(out, data):
    folders = {m: p37.folder_of(m) for m in p37.KEYS}
    v3c, headers = None, []
    for m, folder in folders.items():
        head = json.load(open(os.path.join(folder, "header.json")))
        parts = parts_of(head["cfg"], head["size"])
        sizes = {n: os.path.getsize(os.path.join(folder, n)) for n in ("latents.bin", "weights.bin", "weights_far.bin")}
        assert head["size"] == SIZE and not os.path.exists(os.path.join(folder, "range.bin")), folder
        assert sizes["latents.bin"] == sum(map(sum, parts["pairs"])) and sizes["weights.bin"] == parts["near"] \
            and sizes["weights_far.bin"] == parts["far"], (folder, sizes, parts)
        assert sum(sizes.values()) == WHOLE["v3c"] == p37.record_of(m)["bytes"], (folder, sizes)
        assert v3c is None or parts == v3c, "the layout of %s differs" % folder
        v3c = parts
        headers.append(os.path.getsize(os.path.join(folder, "header.json")))
    records = {r["run_id"]: r for r in lines("results/runs_pc.jsonl") if r.get("run_id") in SC.values()}
    v3sc = None
    for m, run in SC.items():
        rec = records[run]
        parts = parts_of(rec["config"], rec["resolution"])
        assert rec["name"].endswith("_v3sc") and rec["material"] == m, run
        assert sum(map(sum, parts["pairs"])) * 8 == rec["latent_bits"], run
        assert (parts["near"] + parts["far"]) * 8 == rec["mlp_bits"], run
        assert kept_bytes(parts, len(parts["pairs"][0]) - 1) == rec["bytes"] == WHOLE["v3sc"], run
        assert v3sc is None or parts == v3sc, run
        v3sc = parts
    on_disk = [f for f in sorted(glob.glob("out/p34_*_v3sc")) if os.path.exists(os.path.join(f, "latents.bin"))]
    for f in on_disk:                                                 # a second check of the v3sc arithmetic on real files
        got = [os.path.getsize(os.path.join(f, n)) for n in ("latents.bin", "weights.bin", "weights_far.bin")]
        assert got == [sum(map(sum, v3sc["pairs"])), v3sc["near"], v3sc["far"]], (f, got)
    assert kept_bytes(v3c, 0) == LEVEL0_ONLY, kept_bytes(v3c, 0)
    assert all(x == int(x) for c in (v3c, v3sc) for layer in c["pairs"] for x in layer)    # every pair ends on a whole byte
    codecs = {"v3c": v3c, "v3sc": v3sc}
    n_pairs = len(v3c["pairs"][0])
    print("check: v3c, 8 folders: parts add up to latents.bin + weights.bin + weights_far.bin = %d; level 0 only = %d" % (
        WHOLE["v3c"], kept_bytes(v3c, 0)))
    print("check: v3sc, 8 records (%s): parts add up to %d; the same on the files of %s" % (
        " ".join(SC.values()), WHOLE["v3sc"], " ".join(on_disk) or "no folder"))

    out += ["## 1. File size", "", "Bytes of each pair of grids. The same for all eight materials. v3c: from the files "
        "of the eight "
            "folders; v3sc: from the configs of %s (header not included; header.json of v3c is %d to %d bytes)." % (
                ", ".join(SC.values()), min(headers), max(headers)), ""]
    number = lambda v: "{:,}".format(int(v))  # noqa: E731
    rows = [["levels %d-%d" % (2 * j, 2 * j + 1)] + [number(codecs[c]["pairs"][i][j]) for c in codecs for i in (0, 1)]
            for j in range(n_pairs)]
    rows += [["near decoder", "{:,}".format(v3c["near"]), "", "{:,}".format(v3sc["near"]), ""],
             ["far decoder", "{:,}".format(v3c["far"]), "", "{:,}".format(v3sc["far"]), ""]]
    out += table(["part", "v3c layer 0", "v3c layer 1", "v3sc layer 0", "v3sc layer 1"], rows)
    variants = [("full (pairs 0-5, both decoders)", n_pairs - 1)] + \
        [("pairs 0-%d, both decoders" % j, j) for j in range(n_pairs - 2, 0, -1)] + [("level 0 only (pair 0, near decoder)", 0)]
    data["size"] = {"header_json_bytes_v3c": headers, "parts": codecs, "variants": {}}
    rows = []
    for label, top in variants:
        cells = [label]
        for c, parts in codecs.items():
            b = kept_bytes(parts, top)
            data["size"]["variants"].setdefault(c, {})[label] = {"bytes": b, "share": b / WHOLE[c], "bpp": b * 8 / SIZE ** 2}
            cells += ["{:,}".format(b), "%.1f%%" % (100 * b / WHOLE[c]), "%.3f" % (b * 8 / SIZE ** 2)]
        rows.append(cells)
    out += table(["kept", "v3c bytes", "of full", "bpp", "v3sc bytes", "of full", "bpp"], rows)
    out += ["bpp = bits of the file per texel of level 0.", ""]
    return codecs


# ---- 2. rivals with level 0 only ---------------------------------------------------------------------------------------
def section_rivals(out, data, codecs):
    basis, _ = basis_report.load()
    first = {k: dict(r, bits=[r["bits"][0]] + [0] * 5, astc_bits=[r["astc_bits"][0]] + [0] * 5) for k, r in basis.items()}
    l0 = kept_bytes(codecs["v3c"], 0)
    bpp0 = l0 * 8 / SIZE ** 2
    rows = {}
    for m in p37.KEYS:
        rec = p37.record_of(m)
        whole, level0 = basis_report.basis_mixes(basis, m), rec["mips"][0]["psnr_all"]
        rows[m] = {"run": rec["run_id"], "level0_psnr": level0,
                   "whole_vs_full": basis_report.against(whole, rec["bpp"], level0)["need"],
                   "level0_vs_level0": basis_report.against(
                       basis_report.basis_mixes(first, m), bpp0, level0)["need"],
                   "whole_vs_level0": basis_report.against(whole, bpp0, level0)["need"]}
    anchor = med([r["whole_vs_full"]["ratio"] for r in rows.values()])
    assert "%.4f" % anchor == BASIS_MEDIAN, "the anchor is not reproduced: %.4f, not %s" % (anchor, BASIS_MEDIAN)
    print("check: Basis whole chain against the whole v3c file, median %.4f = %s (P37)" % (anchor, BASIS_MEDIAN))
    avif = json.load(open("results/avif_report.json"))
    a0 = avif["v3c_level0_only"]
    a_rows = {m: r["v3c"]["bytes"] / r["level0_only_bytes"] for m, r in avif["rows"].items()}
    assert abs(med(a_rows.values()) - a0["median"]) < 1e-12
    keys = ("whole_vs_full", "level0_vs_level0", "whole_vs_level0")
    stat = {k: {"median": med([r[k]["ratio"] for r in rows.values()]),
                "above_1": sum(r[k]["ratio"] > 1 for r in rows.values()),
                "lower_bounds": sum(r[k]["bound"] for r in rows.values())} for k in keys}
    data["rivals"] = {"v3c_level0_bytes": l0, "basis": rows, "basis_summary": stat,
                      "avif_v3c_level0_only": a0, "avif_ratios": a_rows}
    out += ["## 2. Basis and AVIF when v3c stores level 0 only", "",
            "Rival bytes for the level-0 PSNR of the v3c file, divided by the v3c bytes. Above 1: v3c is smaller. v3c level 0 only "
            "is %s bytes." % "{:,}".format(l0), ""]
    ratio = lambda x: "%.2f%s" % (x["ratio"], " (bound)" if x["bound"] else "")  # noqa: E731
    body = [[NAMES.get(m, m.replace("acg_", "").capitalize())] + [ratio(r[k]) for k in keys] + ["%.2f" % a_rows[m]]
            for m, r in rows.items()]
    body.append(["**median**"] + ["**%.2f**" % stat[k]["median"] for k in keys] + ["**%.2f**" % a0["median"]])
    body.append(["above 1"] + ["%d of 8" % stat[k]["above_1"] for k in keys] + ["%d of %d" % (a0["above"], a0["n"])])
    out += table(["material", "Basis whole / v3c whole (anchor)", "Basis level 0 / v3c level 0", "Basis whole / v3c level 0",
                  "AVIF level 0 / v3c level 0"], body)
    out += ["- Basis bytes are the sizes of the .ktx2 files, container headers included, one file per texture and level "
        "(so level 0 "
            "only pays one header per texture). The v3c bytes here do not include header.json, as in P37.",
            "- Basis whole chain against v3c level 0 is a real case: Basis gives ASTC blocks, and a device cannot make ASTC mips "
            "without a decode, a filter and a new encode.",
            "- AVIF: copied from `results/avif_report.json` (key v3c_level0_only); there header.json is counted on the v3c "
            "side.", ""]
    return stat, a0


# ---- 3. one far tile ----------------------------------------------------------------------------------------------------
def timing(out, data):
    ns, runs = {}, {}
    for device, (path, name, orders, want) in TIMING.items():
        records = lines(path)
        for codec, expect in want.items():
            found = [[r for r in records if r.get("name") == name % (codec, o)][-1] for o in orders]
            ms = sum(r["gpu_ms_per_frame"] for r in found) / len(found)
            assert "%.2f" % ms == expect, "%s %s: %.4f ms, the README has %s" % (device, codec, ms, expect)
            assert all(r["pixels_per_frame"] == SIZE ** 2 for r in found)
            ns[device, codec], runs[device, codec] = ms * 1e6 / SIZE ** 2, [r["run_id"] for r in found]
            print("check: %s %s, level 0 at 2048x2048: %.4f ms (%s) = %s" % (
                device, codec, ms, ", ".join(runs[device, codec]), expect))
    data["timing"] = {"%s %s" % k: {"ns_per_texel": v, "level0_ms": v * SIZE ** 2 / 1e6, "runs": runs[k]}
                      for k, v in ns.items()}
    return ns, runs


def own_ns(ns, device, codec, level):
    """Own levels 2 and up use the far decoder. In v3sc it has the size of v3c's decoder, so the v3c time stands for it."""
    return ns[device, "v3c" if level >= 2 else codec]


def section_tile(out, data, ns, runs):
    out += ["## 3. One far tile (64x64 with a 1-texel border, 66x66) on demand", "",
            "Time per texel from the measured time of every texel of level 0 at 2048x2048, half precision, mean of two "
            "run orders: " +
            "; ".join("%s %s %.2f ms (%s)" % (d, c, ns[d, c] * SIZE ** 2 / 1e6, ", ".join(runs[d, c])) for d, c in ns) +
            ". The time of the 2x2 filter and of the normal's new length is NOT measured and is not in these numbers. "
            "At 120 Hz a frame has %.2f ms for everything." % BUDGET_MS, "", "Texels to decode for one tile:", ""]
    levels = range(1, 6)
    counts = {k: {"own": tile_decodes(k, k), "from level 0": tile_decodes(k, 0), "from level 1": tile_decodes(k, 1)}
              for k in levels}
    out += table(["level", "own", "made from level 0", "made from level 1"],
                 [[k] + ["{:,}".format(v) for v in counts[k].values()] for k in levels])
    data["tile"] = {"texels": counts, "ms": {}}
    for codec in ("v3c", "v3sc"):
        body = []
        for k in levels:
            cells = [k]
            for device in DEVICES:
                each = {s: own_ns(ns, device, codec, k) if s == "own" else ns[device, codec] for s in counts[k]}
                ms = {s: n * each[s] / 1e6 for s, n in counts[k].items()}
                data["tile"]["ms"].setdefault(codec, {}).setdefault(device, {})[k] = ms
                cells += ["%.3f" % v if v < 1 else "%.2f" % v for v in ms.values()]
            body.append(cells)
        out += ["%s, ms for one tile:" % codec, ""]
        out += table(["level", "M5 own", "M5 from 0", "M5 from 1", "iPhone own", "iPhone from 0", "iPhone from 1"], body)
    out += ["Level 1 needs no making: it is in pair 0 and is decoded directly (the \"own\" column). Level 5 from level "
        "0 is the whole "
            "level 0. v3sc \"own\" at levels 2 and up uses its far decoder, which has the size of v3c's, so the v3c "
            "time per texel is "
            "used there (an estimate).", ""]


# ---- 4. small levels that stay in memory --------------------------------------------------------------------------------
def section_resident(out, data, codecs, ns):
    full, l0 = WHOLE["v3c"], kept_bytes(codecs["v3c"], 0)
    base = material_bytes(full)
    out += ["## 4. Small levels kept in memory, made one time at load (v3c)", "",
            "Levels r and smaller as plain 8-bit texels, 8 bytes per texel. The cache design keeps levels 5 and up in %d slots of "
            "%s bytes per material for both files (%s bytes), so for a level-0 file a material takes: file %s + those "
            "slots + plain "
            "levels r to 4. r = 6 is the same as r = 5, because level 5 is in the cache already. In every case the level-0 file "
            "drops %s bytes of grids and far decoder." % (
                N_LEVELS - ALWAYS_FROM, "{:,}".format(CACHED_TILE), "{:,}".format(ALWAYS_BYTES), "{:,}".format(l0),
                "{:,}".format(full - l0)), ""]
    cases = [("full file", full, None)] + [("level 0 only, r = %d" % r, l0, r) for r in range(1, 7)]
    body, data["resident"] = [], {"per_material": {}, "totals": {}}
    for label, file_bytes, r in cases:
        total = material_bytes(file_bytes, r)
        made = list(range(2, min(r or 0, ALWAYS_FROM)))           # level 1 is decoded directly
        need = "none" if not made else str(made[0]) if len(made) == 1 else "%d to %d" % (made[0], made[-1])
        data["resident"]["per_material"][label] = {"plain_levels_r_and_smaller": resident_bytes(r) if r else 0,
                                                   "gpu_bytes": total, "made_on_demand": need}
        body.append([label, "{:,}".format(resident_bytes(r)) if r else "-", "{:,}".format(total - file_bytes),
                     "%.3f" % (total / MB), "%+.3f" % ((total - base) / MB), need])
    out += table(["case", "plain levels r and smaller, bytes", "resident above the file, bytes", "GPU MB per material",
                  "against full", "tiles still made on demand, levels"], body)
    for cache in CACHES:
        out += ["Total GPU MB with a cache of %s tiles (%.2f MB; page table and feedback picture not counted):" % (
            "{:,}".format(cache), cache * CACHED_TILE / MB), ""]
        body = []
        for label, file_bytes, r in cases[:-1]:                       # r = 6 equals r = 5
            vals = {n: (n * material_bytes(file_bytes, r) + cache * CACHED_TILE) / MB for n in COUNTS}
            data["resident"]["totals"].setdefault(str(cache), {})[label] = vals
            body.append([label] + ["%.1f" % vals[n] for n in COUNTS])
        out += table(["case"] + ["%d materials" % n for n in COUNTS], body)
    load = {d: ns[d, "v3c"] * SIZE ** 2 / 1e6 for d in DEVICES}
    data["resident"]["load_ms_per_material"] = {d: {"level 0": v, "level 1": v / 4} for d, v in load.items()}
    one = ", ".join("%.1f ms on the %s" % (v, d) for d, v in load.items())
    quarter = ", ".join("%.1f ms" % (v / 4) for v in load.values())
    many = ", ".join("%.2f s on the %s" % (v * COUNTS[-1] / 1000, d) for d, v in load.items())
    out += ["One-time cost at load, per material: a decode of the whole level 0 takes %s (from level 1 a quarter: %s). "
            "The filter is not measured. For %d materials, from level 0: %s." % (one, quarter, COUNTS[-1], many), ""]


# ---- 5. the three camera moves ------------------------------------------------------------------------------------------
def simulate():
    """The frames of cache_sim.main(), no repeat, for each move; checked against r1626. Writes no record."""
    sim = [r for r in lines("results/runs.jsonl") if r.get("name") == "p15_3_cache_sim"][-1]
    assert sim["run_id"] == "r1626"
    cache_sim.rp.W, cache_sim.rp.H, cache_sim.rp.PITCH_DEG = cache_sim.W, cache_sim.H, 25.0
    u0, v0, lod, hit = cache_sim.rp.plane_lookup(cache_sim.SIZE, cache_sim.WORLD_TILE)
    fps, out = cache_sim.FPS, {}
    for move, (speed, turn) in cache_sim.MOVES.items():
        frames = []
        for f in range(fps + 1):
            yaw = np.radians(turn) * f / fps
            u = u0 * np.cos(yaw) - v0 * np.sin(yaw)
            v = u0 * np.sin(yaw) + v0 * np.cos(yaw) + speed * cache_sim.TEXELS_PER_M * f / fps
            frames.append(cache_sim.tiles_of_frame(u, v, lod, hit, False))
        seen, keep = frames[0], [frames[0]]
        for t in frames[1:]:
            keep.append(t[~np.isin(t, seen)])
            seen = np.union1d(seen, t)
        capacity = 1.25 * len(frames[0])
        fixed = lru_keys(frames, capacity)
        assert [len(x) for x in fixed] == cache_sim.lru(frames, capacity), "lru_keys differs from cache_sim.lru"
        needed = np.array([by_level(t) for t in frames])
        new = {"no eviction": np.array([by_level(t) for t in keep]), "LRU 1.25": np.array([by_level(t) for t in fixed])}
        want = sim["moves"][move]["no_repeat"]
        total = new["no eviction"].sum(1)
        got = [int(needed.sum(1)[0]), float(needed.sum(1).mean()), len(seen), float(total[1:].mean()), int(total[1:].max())]
        assert got == [want[k] for k in ("tiles_needed_first_frame", "tiles_needed_per_frame_mean", "tiles_after_one_second",
                                         "new_tiles_per_frame_mean", "new_tiles_per_frame_max")], (move, want)
        lru_total, w = new["LRU 1.25"].sum(1), want["lru"]["1.25"]
        assert [int(capacity), float(lru_total[1:].mean()), int(lru_total[1:].max())] == [
            w["capacity_tiles"], w["decodes_per_frame_mean"], w["decodes_per_frame_max"]], (move, w)
        print("check: %s: the sums over the levels equal r1626 (needed, one second, new per frame, LRU 1.25)" % move,
              flush=True)
        out[move] = {"needed": needed, "new": new}
    return out


def variants(ns, device):
    """{name: ns of one new tile at each level}, v3c. Levels 5 and up are in the cache in every case, so they cost 0."""
    def per_level(texels):
        return np.array([texels(k) * ns[device, "v3c"] if k < ALWAYS_FROM else 0.0 for k in range(N_LEVELS)])

    out = {"own levels": per_level(lambda k: tile_decodes(k, k))}
    for source in (0, 1):
        out["level 0 only, made from level %d (r = 5)" % source] = per_level(
            lambda k, s=source: tile_decodes(k, k if k < 2 else s))
    for r in (4, 3, 2):                                               # resident levels cost 0; the others from level 1
        out["level 0 only, r = %d%s" % (r, ", the rest from level 1" if r > 2 else ", nothing made")] = per_level(
            lambda k, r=r: 0 if k >= r else tile_decodes(k, k if k < 2 else 1))
    return out


def section_moves(out, data, ns):
    sims = simulate()
    out += ["## 5. The three camera moves (v3c)", "",
            "The 1920x1080 ground plane of `scripts/cache_sim.py`, 60 frames per second, one second, every tile of the "
            "plane its own "
            "tile. This is geometry and arithmetic. It is not a measurement in an engine. The sums over the levels "
            "equal the recorded "
            "simulation r1626.", "",
            "New tiles per level in the 60 moving frames, sum (first frame: tiles needed from an empty cache):", ""]
    body, data["moves"] = [], {}
    for move, s in sims.items():
        stats = lambda v: {"sum": v.sum(0).tolist(), "mean": v.mean(0).tolist(), "max": v.max(0).tolist()}  # noqa: E731
        data["moves"][move] = {"needed_first_frame": s["needed"][0].tolist(), "needed_mean": s["needed"].mean(0).tolist(),
                               "new": {c: stats(v[1:]) for c, v in s["new"].items()}, "ms": {}}
        for label, row in (("first frame", s["needed"][0]), ("no eviction", s["new"]["no eviction"][1:].sum(0)),
                           ("LRU 1.25", s["new"]["LRU 1.25"][1:].sum(0))):
            body.append([move, label] + [int(v) for v in row[:ALWAYS_FROM]] + [int(row[ALWAYS_FROM:].sum())])
    out += table(["move", "count", "L0", "L1", "L2", "L3", "L4", "L5 and up"], body)
    out += ["Decode time per frame with the fixed cache (LRU, 1.25 times the first frame): mean, slowest frame, first "
        "frame from an "
            "empty cache, in ms. Levels 5 and up are in the cache before the move in every row. \"Made from level 0 or "
            "1\" makes each "
            "tile by itself (nothing shared between tiles). The same with no eviction is in `%s`." % JSON_OUT, ""]
    body = []
    for move, s in sims.items():
        for name in variants(ns, DEVICES[0]):
            cells = [move, name]
            for device in DEVICES:
                cost = variants(ns, device)[name]
                for cache, new in s["new"].items():
                    ms = new @ cost / 1e6
                    first = float(s["needed"][0] @ cost / 1e6)
                    data["moves"][move]["ms"].setdefault(name, {}).setdefault(device, {})[cache] = {
                        "mean": float(ms[1:].mean()), "max": float(ms[1:].max()), "first": first}
                got = data["moves"][move]["ms"][name][device]["LRU 1.25"]
                cells += ["%.2f" % got["mean"], "%.2f" % got["max"], "%.1f" % got["first"]]
            body.append(cells)
    out += table(["move", "case", "M5 mean", "M5 most", "M5 first", "iPhone mean", "iPhone most", "iPhone first"], body)
    data["moves_note"] = "geometry and arithmetic, not a measurement in an engine; LRU capacity 1.25 times one frame"


def summary(data, stat, avif):
    v = data["size"]["variants"]["v3c"]
    zero = v["level 0 only (pair 0, near decoder)"]
    t = data["tile"]["ms"]["v3c"]["iPhone 17 Pro Max"]
    m = data["moves"]
    names = list(m["run"]["ms"])
    worst = lambda name, device: max(x["ms"][name][device]["LRU 1.25"]["max"] for x in m.values())  # noqa: E731
    iphone = DEVICES[1]
    res = data["resident"]["per_material"]
    return [
        "- File: level 0 only is %s bytes for v3c, %.1f%% less than the whole file (%.3f against %.3f bpp)." % (
            "{:,}".format(zero["bytes"]), 100 * (1 - zero["share"]), zero["bpp"], WHOLE["v3c"] * 8 / SIZE ** 2),
        "- Basis / v3c at the same level-0 PSNR, median of eight: %.2f whole chains; %.2f both level 0 only; %.2f Basis whole "
        "against v3c level 0. AVIF / v3c, both level 0: %.2f." % (
            stat["whole_vs_full"]["median"], stat["level0_vs_level0"]["median"], stat["whole_vs_level0"]["median"], avif["median"]),
        "- One tile on the %s from level 0: level 2 %.2f ms, level 3 %.2f ms, level 4 %.1f ms (its own level: %.3f ms). A 120 Hz "
        "frame is %.2f ms." % (iphone, t[2]["from level 0"], t[3]["from level 0"], t[4]["from level 0"], t[4]["own"], BUDGET_MS),
        "- Slowest frame of the three moves on the %s (decode only, computed): own levels %.1f ms; made from level 0 %.1f ms; from "
        "level 1 %.1f ms; levels 2 and up resident %.1f ms." % (
            iphone, worst(names[0], iphone), worst(names[1], iphone), worst(names[2], iphone), worst(names[-1], iphone)),
        "- GPU bytes per material: full file %.3f MB; level 0 only with r = 5 %.3f MB, r = 4 %.3f MB, r = 3 %.3f MB, r = 2 "
        "%.3f MB." % tuple(res[n]["gpu_bytes"] / MB for n in ["full file"] + ["level 0 only, r = %d" % r for r in (5, 4, 3, 2)]),
        "- All times are arithmetic on the measured decode time of level 0. The filter is not measured. Nothing ran in an engine.",
    ]


def main():
    os.chdir(ROOT)
    out, data = [], {}
    codecs = section_size(out, data)
    stat, avif = section_rivals(out, data, codecs)
    ns, runs = timing(out, data)
    section_tile(out, data, ns, runs)
    section_resident(out, data, codecs, ns)
    section_moves(out, data, ns)
    out += ["## What this does not say", "",
            "- Nothing about quality. Whether made levels are as good as the file's own is the other part of P43.",
            "- No time was measured here. The filter, the memory traffic of the source texels, and a decode in compute with tiles "
            "can all change the times.",
            "- A device could keep decoded source texels and share them between tiles, or spread the work over frames and show a "
            "coarser level meanwhile. Neither is modelled.",
            "- One view (a ground plane) and three moves. A wall that faces the camera wants other tiles (docs/unity-demo.md).",
            "- The resident levels are plain 8-bit texels. A compressed form (ASTC) would be smaller and is not counted here.",
            "- The memory totals are arithmetic on file bytes. A GPU layout can add bytes (docs/unity-demo.md: 16,656 "
            "bytes for the "
            "weights as 32-bit floats, for the files of that demo)."]
    head = ["# P43, the cost part: level 0 only, and the price of a far tile", "",
            "Made by `scripts/p43_cost.py` from files and records. No training, no new encode, no GPU. 1 MB = 10^6 bytes, a cached "
            "tile = %s bytes, as in docs/engine-summary.md." % "{:,}".format(CACHED_TILE), ""] + summary(data, stat, avif) + [""]
    text = "\n".join(head + out) + "\n"
    with open(TABLE_OUT, "w", newline="\n") as f:
        f.write(text)
    with open(JSON_OUT, "w", newline="\n") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    print(text)
    print("wrote %s and %s" % (TABLE_OUT, JSON_OUT))


if __name__ == "__main__":
    main()
