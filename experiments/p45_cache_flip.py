"""P45: P44 again with the other cache that the repo has, the texel cache stored as ASTC 4x4. From how many materials does
v3c then need less GPU memory than ASTC with the same lit picture? Arithmetic and FLIP scores only: no engine, no training.

Why: P44 says 58 materials with a cache of 2,512 tiles, and most of v3c's memory there is the cache (87.5 MB of RGBA8). The
Unity demo also has a cache that stores its tiles as ASTC 4x4 (docs/unity-demo.md, mode 7). It is 2.5 times smaller, but
the second compression costs quality, so ASTC has a lower quality to match and gets smaller too. P44 did not test it.
Henry approved this test, and a commit of the rule before the first score, on 28 Dec 2026.

THE RULE, written on 28 Dec 2026 before the first FLIP score of a v3c picture from this cache.
  All as in P44 (materials, files, light, exposure, FLIP, the 540 ASTC mixes, the search, the mean over the eight), but:
  Target T2 of a material: the score of level 0 of its v3c file AFTER the second compression, by the encoder that runs in
    Unity (AstcEncode.hlsl; here its Python twin, unity/Checks/astc_blocks.py, on tiles with the border of 2 texels).
  A = the mean size of the ASTC rivals at T2.
  V = 2,588,784 bytes: the file with float weights, seven fixed tiles of 13,872 bytes, one page table.
  C = 2,512 tiles of 13,872 bytes, the feedback pictures (0.19 MB), and the three small textures that the tiles of a frame
    pass through (1,627,648 bytes). In all 36.66 MB.
  N = the smallest whole number with N * A > N * V + C. This cache size, because the view of eight walls wants 2,336 tiles.
    GO    N is 32 or less (A above 3.73 MB). Then the scene with many materials is worth a decision by Henry.
    STOP  N is above 32, or A is not above V. Then no scene, and this line of work ends.
  Reported next to it, and they cannot change the word: a second encoder in the cache, astcenc 4x4 -thorough (an upper limit
  for a better encoder, much too slow for a cache); the picture with its own exposure for each case; 628, 1,256 and 4,586
  tiles; without each one material; 0.001 more allowed error; ASTC by the PSNR of the maps.

SEEN BEFORE THE RULE (not a blind test, and the second try at the same gate):
  - All of P44: A = 4.27 MB and N = 58 for the RGBA8 cache. With the same A this cache gives N = 22.
  - For the FIRST recipe this encoder costs 0.69 to 2.91 dB on level 0, and the ASTC rival by PSNR goes from 5.26 to 4.22 MB
    a material (0.80 times). The same factor on 4.27 MB is 3.42 MB, and that is N = 45.

THE CHECKS (`check`), all before the first score:
  1  The Python encoder on the first recipe's level 0 gives the blocks that the GPU wrote on 3 Dec (six tiles of each
     material, at least 98% equal, byte for byte), and the PSNR of the record u0053 (all 1,024 tiles) within 0.02 dB.
  2  astcenc decodes the blocks of the v3c levels to the same bytes as the decoder used here.
  3  Eight saved whole scores of ASTC mixes for each material and picture (P44) come out again (within 1e-6).
  4  tests/test_p45.py: the memory model gives the sizes that docs/unity-demo.md computed for eight materials.
  The saved scores of P44 are used again where they are whole or already above the limit. All others are computed.

WHAT I EXPECT (guesses, written before the run): STOP, seven chances in ten. A between 3.3 and 3.8 MB, N between 31 and 52.
The second compression costs v3c 1 to 4 dB PSNR, more than the first recipe, because v3c is more exact. The score T2 is
above T on all eight. With astcenc -thorough: A between 3.8 and 4.1 MB, N between 25 and 31, so GO there.

THE LIMITS: those of P44. Development materials, one seed, level 0, computed sizes. The Python encoder is not the GPU: on
the first recipe 99.10% of the blocks were equal.

Added on 28 Dec 2026 after the run (32 searches in 10 minutes, one report). The text above and the code are those of commit
2c07cc4, which is older than the first score.
  The word: GO. A is 3.81 MB and N is 30. With one more feedback picture, for more than eight materials, it is 31.
  It is a thin GO. At 32 materials v3c needs 2% less memory than ASTC (119.5 against 122.0 MB), at 64 materials 17% less.
  Without any one material N is 24 to 46, and with 0.001 more allowed error it is 35, which would be STOP. With an exposure
  for each case it is 28, with astcenc -thorough in the cache 28.
  Guesses. Right: T2 is above T on all eight; with -thorough A is 3.90 MB, N is 28, GO. Wrong: the word, A (3.3 to 3.8), N
  (31 to 52), and the cost of the second compression, which is 0.76 to 4.31 dB (guess: 1 to 4). By FLIP, ASTC gets 0.89 times
  smaller, not 0.80 as by PSNR on the first recipe.
  Separate code for the tiles, the light and the maps gives the same targets and scores (within 0.000002) and the same N.
  For this cache Unity measured 53.1 and 57.3 MB with eight materials of the first recipe, and the formats give 56.80.

Changed on 28 Dec 2026 after a review by Codex gpt-6.3-astra (ACCEPT WITH CHANGES; it found 30 with its own code). The rule, the
word, the scores and the search did not change. Corrections:
  - The formula of the rule leaves out four small costs of TexelCache.cs and CodecFile.cs: whole rows of 12 slots, 4,400 bytes of
    the feedback picture, the tile list, one uint for each file. At 30 materials they are 36,464 bytes and the margin was
    28,828. With them N is 31, still GO. The report gives both numbers.
  - "The same lit picture" says too much. It is: a mean FLIP error of five light cases on level 0 that is not higher. On Tiles101 and
    WoodFloor051 the ASTC rival has the higher error in four of the five cases.
  - The word is close to a change: 0.00058 more allowed FLIP error gives STOP (the text above says 0.001).
  - astcenc -thorough in the cache is not an upper limit. It also has another block grid and another layout for AO and roughness.
  - One texture of this layout holds 2,880 slots (16,384 texels high). At 32 materials that is a cache of 2,656 tiles. More
    materials or tiles need more slots in a row.
  Two measurements that the review asked for (`extra`): the ASTC rivals have the higher error at levels 1 to 5 on 39 of 40 pairs
  (all but level 1 of Tiles101), so level 0 alone is kind to ASTC here. And the GPU's own blocks move the FLIP score of a tile by
  at most 0.00005 on the first recipe; the first change of N needs 0.00033.
  Open: 2,512 tiles is the need of eight walls. Nobody has measured what a view of 32 materials needs, and that can turn the result.

Usage, from the repo root (Mac):
  p45_cache_flip.py check | scan | extra | report     report: results/cache_flip.json and results/figures/cache_flip_table.md
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [".", os.path.join(ROOT, "scripts"), os.path.join(ROOT, "unity", "Checks"), HERE]

import astc_blocks as ab  # noqa: E402
import p39_flip as p39  # noqa: E402
import p44_astc_flip as p44  # noqa: E402

SIZE, BORDER = 2048, 2
SLOT = 3 * 68 * 68                                                                # three maps, 8 bits a texel
PASSING = 2 * 68 * (32 * 68) * 4 + 51 * (32 * 17) * 16                            # TexelCache.cs, CacheBytes
FILE = p44.V3C_FILE + p44.FLOAT_WEIGHTS
ENCODERS, ROW = ("built", "thorough"), 12                                         # slots in a row of the cache texture
WORKERS = int(os.environ.get("WORKERS", "6"))


# ---- arithmetic (tests/test_p45.py) ------------------------------------------------------------------------------------
def per_material(file=FILE):
    return file + p44.FIXED_TILES * SLOT + p44.PAGE_TABLE


def cache_bytes(tiles):
    return tiles * SLOT + PASSING + p44.FEEDBACK


def break_even(astc, tiles=p44.TILES, more=0):
    v = per_material()
    return math.floor((cache_bytes(tiles) + more) / (astc - v)) + 1 if astc > v else None


def allocated(n, tiles=p44.TILES, more=0):
    """All bytes that Unity allocates for n materials, by its source (after the review; the rule uses the formula above)."""
    rows = math.ceil((tiles + p44.FIXED_TILES * n) / ROW)
    lists = 5 * max(32, p44.FIXED_TILES * n) * 4                                  # tileBuffer
    return n * (FILE + 4 + p44.PAGE_TABLE) + rows * ROW * SLOT + PASSING + 240 * 135 * 6 + lists + more


def corrected(astc, tiles=p44.TILES, more=0):
    return next((n for n in range(1, 2000) if n * astc > allocated(n, tiles, more)), None)


def most_tiles(n, astc):
    """The largest cache with which n materials still need less memory than ASTC, and the largest one that fits in one texture."""
    return max(t for t in range(8192) if n * astc > allocated(n, t)), 16384 // 68 * ROW - p44.FIXED_TILES * n


# ---- what the cache holds ----------------------------------------------------------------------------------------------
def eight(colour, xy, ao_rough):
    from p18_astc_layouts import rebuild_z
    out = np.zeros(colour.shape[:2] + (8,), np.uint8)
    out[..., :3], out[..., 3:5], out[..., 7], out[..., 6] = colour, xy, ao_rough[..., 0], ao_rough[..., 1]
    out[..., 5] = rebuild_z(out[..., 3], out[..., 4])
    return out


def encoded(maps):
    """The three maps of a level as (fields of the blocks, decoded texels). Tiles start every 64 texels with a border of 2, so
    all tiles share one block grid that starts at texel -2, and a block on an edge is the same in both tiles."""
    big = np.pad(maps, ((BORDER, BORDER), (BORDER, BORDER), (0, 0)), mode="wrap")
    n, out = big.shape[0], []
    for channels, encode, decode in (([0, 1, 2], ab.encode_rgb, ab.decode_rgb), ([3, 4], ab.encode_la, ab.decode_la), ([7, 6], ab.encode_la, ab.decode_la)):
        fields = encode(ab.to_blocks(big[..., channels]))
        out.append((fields, ab.from_blocks(decode(*fields), n, n)))
    return out


def inner(picture):
    return picture[BORDER:-BORDER, BORDER:-BORDER]


def stored(maps, encoder):
    """Level 0 as the cache holds it."""
    if encoder == "built":
        return eight(*[inner(d) for _, d in encoded(maps)])
    from astc_cache_quality import astcenc_level0
    with tempfile.TemporaryDirectory() as work:
        return astcenc_level0(maps, "-thorough", work)


# ---- the checks --------------------------------------------------------------------------------------------------------
def level0_tiles():
    """(x, y) of the level-0 tiles that AstcEncodeCheck.Run wrote. It sorts them by number, so by row, before it writes them."""
    import re
    text = open("unity/Assets/Editor/AstcEncodeCheck.cs").read()
    text = text[text.index("// level, tile x, tile y"):]
    tiles = [tuple(int(v) for v in t) for t in re.findall(r"\{\s*(\d+),\s*(\d+),\s*(\d+)\s*\}", text[:text.index(";")])]
    assert len(tiles) == 12 and [t[0] for t in tiles[:7]] == [0] * 6 + [1], tiles
    return sorted((t[1:] for t in tiles[:6]), key=lambda t: (t[1], t[0]))


def check_encoder(name):
    """Check 1, on the first recipe: the GPU's blocks of six tiles, borders included, and the PSNR of the record (all tiles)."""
    from ntc import metrics, mip_container
    from ntc.data import load_material
    model = mip_container.load(os.path.join("unity", "Assets", "StreamingAssets", "materials", name))
    ref = load_material(model.cfg["material"], model.cfg.get("size"))[0]
    made, same = encoded(model.decode_level(0)), []
    for m, (fields, _) in enumerate(made):
        ours = (ab.pack_rgb if m == 0 else ab.pack_la)(*fields).reshape(513, 513, 16)
        for j, (tx, ty) in enumerate(level0_tiles()):
            raw = np.fromfile("unity/Build/astc_check/%s_L0_%d.blocks" % (name, j), np.uint8).reshape(17, 51, 16)
            same.append((ours[16 * ty:16 * ty + 17, 16 * tx:16 * tx + 17] == raw[:, 17 * m:17 * m + 17]).all(-1).mean())
    rows = next(r for r in p39.lines("results/unity_runs.jsonl") if r.get("name") == "astc_cache_quality")["rows"]
    want = next(r["after"] for r in rows if r["material"] == name)
    got = metrics.psnr(ref, eight(*[inner(d) for _, d in made]))
    text = "%-17s GPU blocks equal: %.2f%%, PSNR %.3f, record %.3f" % (name, 100 * np.mean(same), got, want)
    assert np.mean(same) >= 0.98 and abs(got - want) <= 0.02, text
    return text


def check_material(material):
    from astc_cache_quality import ASTCENC
    folder, rec, _ = p39.materials()[material]
    ref = p39.reference(material)[0]
    ours, _ = p39.decode_v3c(folder, rec, ref)
    with tempfile.TemporaryDirectory() as work:                                   # check 2
        for m, (fields, texels) in enumerate(encoded(ours)):
            path = os.path.join(work, "m%d" % m)
            ab.write_astc(path + ".astc", (ab.pack_rgb if m == 0 else ab.pack_la)(*fields), SIZE + 2 * BORDER, SIZE + 2 * BORDER)
            subprocess.run([ASTCENC, "-dl", path + ".astc", path + ".png"], check=True, capture_output=True)
            got = np.asarray(Image.open(path + ".png").convert("RGBA"))[..., [0, 1, 2] if m == 0 else [0, 3]]
            assert np.array_equal(got, texels), (material, m, int((got != texels).sum()))
    mixes, worst = p44.Mixes(material, p44.astc_records()), 0.0                   # check 3
    for picture in p44.PICTURES:
        scene = p44.Scene(ref, picture)
        whole = [r for r in p39.whole_lines(p44.out_path(picture, material))[1:] if len(r["errors"]) == 5]
        for k in np.random.default_rng(0).choice(len(whole), min(8, len(whole)), replace=False):
            again = scene.errors(mixes.maps(whole[k]["mix"]))
            worst = max(worst, max(abs(a - b) for a, b in zip(again, whole[k]["errors"])))
    assert worst <= 1e-6, (material, worst)
    return "%-17s astcenc decodes the blocks to the same bytes; saved scores within %.1e" % (material, worst)


def check():
    import multiprocessing as mp
    from astc_cache_quality import NAMES
    with mp.Pool(WORKERS) as pool:
        for text in pool.imap(check_encoder, NAMES):
            print(text, flush=True)
        for text in pool.imap(check_material, list(p39.materials())):
            print(text, flush=True)
    print("ALL CHECKS PASSED", flush=True)


# ---- the search --------------------------------------------------------------------------------------------------------
def out_path(encoder, picture, material):
    return "results/flip_cache/%s/%s/%s.jsonl" % (encoder, picture, material)


def scan_one(job):
    from ntc import metrics
    encoder, picture, material = job
    path = out_path(*job)
    if os.path.exists(path):
        return "%s is there" % path
    folder, rec, _ = p39.materials()[material]
    ref, mixes = p39.reference(material)[0], p44.Mixes(material, p44.astc_records())
    scene, held = p44.Scene(ref, picture), stored(p39.decode_v3c(folder, rec, ref)[0], encoder)
    errors, old = scene.errors(held), p39.whole_lines(p44.out_path(picture, material))
    saved = {r["mix"]: r["errors"] for r in old[1:]}
    assert np.allclose(scene.scales, old[0]["scale"], rtol=1e-9), job
    new = [0]

    def errors_of(i, stop):
        e = saved.get(i)
        if e and (len(e) == 5 or sum(e) > stop):
            return e
        new[0] += 1
        return scene.errors(mixes.maps(i), stop_above=stop)

    head = {"what": "target", "encoder": encoder, "picture": picture, "material": material, "source_run": rec["run_id"], "bpp": rec["bpp"], "errors": errors,
            "score": sum(errors) / 5, "score_file": old[0]["score"], "psnr": metrics.psnr(ref, held), "psnr_file": rec["mips"][0]["psnr_all"]}
    rows = []
    p39.search(mixes.order, mixes.down, rec["bpp"] * p44.BAND, errors_of, head["score"], 5, [], rows.append,
               more=lambda i: {"label": mixes.label(i), "psnr": float(mixes.psnr[i])})
    p44.check_saved([head] + rows, mixes.order, mixes.down, rec["bpp"] * p44.BAND)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in [head] + rows))
    os.replace(path + ".part", path)
    return "%-8s %-6s %-17s %d mixes read, %d scored now" % (encoder, picture, material, len(rows), new[0])


def scan():
    import multiprocessing as mp
    jobs = [(e, p, m) for p in p44.PICTURES for e in ENCODERS for m in p39.materials()]
    with mp.Pool(WORKERS) as pool:
        for text in pool.imap_unordered(scan_one, jobs):
            print(text, flush=True)
    print("SCAN DONE", flush=True)


# ---- after the review: the smaller levels, and the GPU's own blocks ----------------------------------------------------
def smaller_levels(material):
    """[level, score of v3c in the cache, score of the ASTC rival of level 0], levels 1 to 5, each with its own exposure."""
    from p18_astc_layouts import TEXTURES, rebuild_z, roundtrip
    from v2_shader_bench import load
    folder, _, _ = p39.materials()[material]
    ref, model, rows = p39.reference(material), load(folder), []
    layout, mix = next(r for r in p39.whole_lines(out_path("built", "pooled", material)) if r.get("first"))["label"].split(": ")
    with tempfile.TemporaryDirectory() as work:
        for k in range(1, 6):
            held = stored(np.asarray(model.decode_level(k), np.uint8), "built")
            rival, z = np.zeros_like(held), False
            for texture, block in zip(p44.LAYOUTS[layout], mix.split()):
                d = roundtrip(TEXTURES[texture][0](ref[k]), block, texture, work)[0]
                for slots, channels in p44.PLACE[texture].items():
                    rival[..., list(slots)] = d[..., list(channels)]
                z = z or texture == "normal"
            if not z:
                rival[..., 5] = rebuild_z(rival[..., 3], rival[..., 4])
            scene = p44.Scene(ref[k], "pooled")
            rows.append([k, sum(scene.errors(held)) / 5, sum(scene.errors(rival)) / 5])
    return rows


def gpu_shift(name):
    """The FLIP score with the GPU's blocks minus the one with the Python blocks, on six tiles of the first recipe, for one tile area."""
    from astc_cache_quality import ASTCENC
    from ntc import mip_container
    from ntc.data import load_material
    model = mip_container.load(os.path.join("unity", "Assets", "StreamingAssets", "materials", name))
    ref = load_material(model.cfg["material"], model.cfg.get("size"))[0]
    twin = stored(model.decode_level(0), "built")
    maps = [twin[..., :3].copy(), twin[..., 3:5].copy(), twin[..., [7, 6]].copy()]
    with tempfile.TemporaryDirectory() as work:
        for j, (tx, ty) in enumerate(level0_tiles()):
            raw = np.fromfile("unity/Build/astc_check/%s_L0_%d.blocks" % (name, j), np.uint8).reshape(17, 51, 16)
            for m in range(3):
                path = os.path.join(work, "t")
                ab.write_astc(path + ".astc", raw[:, 17 * m:17 * m + 17].reshape(-1, 16), 68, 68)
                subprocess.run([ASTCENC, "-dl", path + ".astc", path + ".png"], check=True, capture_output=True)
                d = np.asarray(Image.open(path + ".png").convert("RGBA"))[2:66, 2:66]
                maps[m][64 * ty:64 * ty + 64, 64 * tx:64 * tx + 64] = d[..., [0, 1, 2] if m == 0 else [0, 3]]
    scene = p44.Scene(ref, "pooled")
    return (sum(scene.errors(eight(*maps))) - sum(scene.errors(twin))) / 5 * 1024 / 6


def extra():
    import multiprocessing as mp
    from astc_cache_quality import NAMES
    with mp.Pool(WORKERS) as pool:
        levels, shift = pool.map_async(smaller_levels, list(p39.materials()), 1), pool.map_async(gpu_shift, NAMES, 1)
        out = {"levels": dict(zip(p39.materials(), levels.get())), "gpu_shift": dict(zip(NAMES, shift.get()))}
    json.dump(out, open("results/cache_flip_extra.json", "w"), indent=1)
    print(json.dumps(out["gpu_shift"]), flush=True)


# ---- the report --------------------------------------------------------------------------------------------------------
def flip_of_word():
    """The smallest extra FLIP error for ASTC with which the word of the rule is STOP."""
    found = {m: p39.whole_lines(out_path("built", "pooled", m)) for m in p39.materials()}
    full = {m: [(sum(r["errors"]) / 5 - f[0]["score"], r["down"]) for r in f[1:] if len(r["errors"]) == 5] for m, f in found.items()}
    for extra_error in sorted({0.0} | {d for rows in full.values() for d, _ in rows if 0 < d <= max(p39.TOLERANCES)}):
        astc = sum(p44.to_bytes(next(down for d, down in rows if d <= extra_error)) for rows in full.values()) / len(full)
        if p44.word_of(break_even(astc)) == "STOP":
            return extra_error


def report():
    from astc_layouts_report import mean, med
    records, rows = p44.astc_records(), {}
    for material, (_, rec, _) in p39.materials().items():
        mixes, row = p44.Mixes(material, records), {}
        for encoder in ENCODERS:
            for picture in p44.PICTURES:
                found = p39.whole_lines(out_path(encoder, picture, material))
                if not found:
                    raise SystemExit("NOT COMPLETE, nothing is written: %s %s %s" % (encoder, picture, material))
                head = found[0]
                p44.check_saved(found, mixes.order, mixes.down, head["bpp"] * p44.BAND)
                fig = p39.figures_of(head["score"], head["bpp"], found[1:], 5, float(mixes.down.max()))
                loose = fig["by_tolerance"][0.001] or fig["figure"]
                enough = mixes.down[mixes.psnr >= head["psnr"]]
                row[encoder + " " + picture] = {
                    "score": head["score"], "score_file": head["score_file"], "psnr": head["psnr"], "psnr_file": head["psnr_file"], "match": fig["match"],
                    "bytes": p44.to_bytes(fig["figure"] * head["bpp"]), "bytes_0.001": p44.to_bytes(loose * head["bpp"]), "label": fig["first"]["label"] if fig["match"] else None,
                    "bytes_psnr": p44.to_bytes(float(enough.min() if len(enough) else mixes.down.max()))}
        rows[material] = row
    p44_rivals = json.load(open("results/astc_flip.json"))["materials"]
    columns = {"the encoder in Unity, FLIP (the rule)": ("built pooled", "bytes"), "the same, 0.001 more error": ("built pooled", "bytes_0.001"),
               "the same, an exposure for each case": ("built each", "bytes"), "the same, ASTC by the PSNR of the maps": ("built pooled", "bytes_psnr"),
               "astcenc -thorough in the cache, FLIP": ("thorough pooled", "bytes"), "the same, an exposure for each case (-thorough)": ("thorough each", "bytes")}
    sums = {}
    for key, (run, what) in columns.items():
        v = {m: r[run][what] for m, r in rows.items()}
        a = mean(list(v.values()))
        sums[key] = {"mean": a, "median": med(list(v.values())), "break_even": {t: break_even(a, t) for t in p44.CACHES}, "corrected": {t: corrected(a, t) for t in p44.CACHES},
                     "without": {m: corrected(mean([x for k, x in v.items() if k != m])) for m in v}}
    main = sums["the encoder in Unity, FLIP (the rule)"]
    n = main["break_even"][p44.TILES]
    word, unmatched = p44.word_of(n), [m for m, r in rows.items() if not r["built pooled"]["match"]]
    show = lambda b: "never" if b is None else str(b)  # noqa: E731
    mb = lambda b: "%.2f MB" % (b / 1e6)  # noqa: E731
    now, (most, fits) = main["corrected"][p44.TILES], most_tiles(p44.GATE, main["mean"])
    flips = flip_of_word()
    more = json.load(open("results/cache_flip_extra.json"))
    pairs = [(v, a) for rows_ in more["levels"].values() for _, v, a in rows_]
    out = ["# The texel cache stored as ASTC: GPU memory of v3c against ASTC with a mean FLIP error that is not higher (P45)", "",
           "Eight development materials, one seed, level 0 scored, whole chains counted, sizes computed. The rule and the checks:",
           "`experiments/p45_cache_flip.py`. Records: `results/flip_cache/`. The cache without the second compression: `astc_flip_table.md`.", "",
           "**The word of the rule: %s, from %s materials on (the gate is %d).** With every allocation of the Unity code counted it is **%s**. A development result, computed, not measured." % (
               word, show(n), p44.GATE, show(now)), "",
           "- ASTC takes %s at the mean. v3c takes %s for each material and %s for a cache of %d tiles." % (mb(main["mean"]), mb(per_material()), mb(cache_bytes(p44.TILES)), p44.TILES),
           "- The saving at 32 materials is %.1f%%, at 64 materials %.1f%%." % tuple(100 * (1 - allocated(k) / (k * main["mean"])) for k in (32, 64)),
           "- %.5f more allowed FLIP error for ASTC turns the word into STOP." % (math.ceil(flips * 1e5) / 1e5),
           "- 2,512 tiles is the need of a view of eight walls. What 32 materials need is not measured. At 32 materials the saving is gone above %s tiles, and one texture holds %s." % (
               format(most, ","), format(fits, ",")),
           "- The caches of 4,586 tiles, and more than %d materials with 2,512 tiles, need more slots in a row than the texture has now." % ((16384 // 68 * ROW - p44.TILES) // p44.FIXED_TILES),
           "- Only level 0 is matched. At levels 1 to 5 the same ASTC mixes have the higher error in %d of %d pairs." % (sum(a > v for v, a in pairs), len(pairs)),
           "- With the cache without the second compression (P44) the number is 58, and that word is STOP: `astc_flip_table.md`.", ""]
    if unmatched:
        out += ["No ASTC mix matches on: %s. The word %s on it." % (", ".join(unmatched), "DEPENDS" if p44.depends(word, unmatched) else "does not depend"), ""]
    out += ["| cache and measure | ASTC, mean | median | " + " | ".join("break-even, %d tiles" % t for t in p44.CACHES) + " | 2,512 tiles, the formula of the rule | 2,512 tiles, without one material |", "|" + "---|" * 9]
    for key, s in sums.items():
        left = [x if x is not None else float("inf") for x in s["without"].values()]
        out.append("| %s | %s | %s | %s | %s | %s to %s |" % (key, mb(s["mean"]), mb(s["median"]), " | ".join(show(s["corrected"][t]) for t in p44.CACHES), show(s["break_even"][p44.TILES]), min(left), max(left)))
    out += ["", "| material | PSNR: file / Unity's encoder / -thorough | FLIP: file / Unity's encoder / -thorough | ASTC for the file (P44) | for Unity's encoder | its mix | for -thorough |", "|" + "---|" * 7]
    for m, r in rows.items():
        b, t = r["built pooled"], r["thorough pooled"]
        out.append("| %s | %.2f / %.2f / %.2f dB | %.4f / %.4f / %.4f | %s | %s%s | %s | %s%s |" % (
            p39.name(m), b["psnr_file"], b["psnr"], t["psnr"], b["score_file"], b["score"], t["score"], mb(p44_rivals[m]["pooled"]["bytes"]),
            "" if b["match"] else "above ", mb(b["bytes"]), b["label"] or "-", "" if t["match"] else "above ", mb(t["bytes"])))
    text = "\n".join(out) + "\n"
    json.dump({"word": word, "break_even": n, "corrected": now, "error_that_gives_stop": flips, "V": per_material(), "cache": cache_bytes(p44.TILES), "summary": sums, "materials": rows}, open("results/cache_flip.json", "w"), indent=1)
    open("results/figures/cache_flip_table.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("check", "scan", "extra", "report"):
        raise SystemExit(__doc__)
    {"check": check, "scan": scan, "extra": extra, "report": report}[what]()
