"""P44, stage 0: how much GPU memory ASTC needs for the lit picture of a v3c file, and from how many materials v3c with a
texel cache then needs less. Arithmetic and FLIP scores only: no engine, no GPU, no training, no new encode.

Why: one claim is left after P42: with many materials, all v3c files plus one texel cache need less GPU memory than ASTC
textures of the same quality. "The same quality" was the PSNR of the maps. P39 showed that the gain over Basis shrinks
from 2.09 to 1.29 times when the lit picture is scored with FLIP. Nobody has measured this for ASTC. The plan is in the
vault (greybrick-p44-plan-gpu-memory-2026-12-25). Henry approved stage 0, with FLIP as the main measure, on 28 Dec 2026.

THE RULE, written on 28 Dec 2026 before the first FLIP score of an ASTC mix.
  Materials: the eight development materials, the v3c files of P36c, seed 0 (out/p36c_*_v3c), as P39 test A.
  Picture, light, exposure and FLIP: those of experiments/p39_flip.py, not changed. Its code is used.
  Target T of a material: the score of its v3c file in P39 (results/flip/dev/<material>.jsonl).
  Rival: the ASTC mix with the smallest chain on the GPU (12 levels, 128 bits for each block) whose score is at most T.
    No tolerance. ASTC gets the five layouts and the six square block sizes, -exhaustive: 540 mixes. The search goes
    through the mixes in the order of their size and drops none by its PSNR (the loop `search` of P39).
  A = the mean of the rival sizes over the eight materials, in bytes. The mean, because a scene adds the sizes.
  V = what one more material costs with v3c: 2,735,616 bytes (the file with its weights as 32-bit floats, seven fixed
    cache tiles, one page table). C = 2,512 tiles of 34,848 bytes plus 0.19 MB of feedback pictures.
  Break-even N = the smallest whole number with N * A > N * V + C.
    GO    N is 32 or less. Then the scene of the plan (stages 1 to 3) is worth a decision by Henry.
    STOP  N is above 32, or A is not above V. Then the stages 1 to 3 do not run, and the claim is only
          "above N materials, by arithmetic".
  This is A of about 5.48 MB or more for GO.
  If no mix of a material has a score at most T: its largest mix counts, the result is marked as a limit, and the
    report says if the word depends on it.
  Reported next to it, and they cannot change the word:
    - the same numbers with the ASTC mix chosen by the PSNR of the maps;
    - the caches of 628, 1,256 and 4,586 tiles; the memory ratio at 30, 32 and 64 materials;
    - the break-even without each one of the eight materials, and with 0.001 more allowed error;
    - the best ASTC score at equal memory (at most 1.01 times the v3c file);
    - a second picture with its own exposure for each of the five cases (1 / the 99th percentile of that case alone).
      P39 has one exposure for all cases, and on Tiles101 and WoodFloor051 the highlight of case 5 makes the other
      four cases almost black. The v3c file is scored again in this picture, with the same search.

SEEN BEFORE THE RULE (so this is not a blind test):
  - By PSNR the eight ASTC mixes have a mean of 6.30 MB. That is a break-even of 25.
  - The Basis mixes that matched v3c in P39 take 4.56 MB on the GPU at the mean (1.25 to 7.81). Basis blocks are ASTC
    blocks with an extra loss, so the best ASTC of the same block sizes should match too. That is a break-even near 49.

THE CHECKS (`check`), all before the first score of an ASTC mix:
  1  Each kept level-0 decode of P18 (runs_cache/astc_layouts_<material>/level0) has the bits and the squared errors of
     its record (errors within 1e-9).
  2  The v3c file, decoded and scored again now, gives the five errors that P39 stored (within 1e-6).
  3  The maps of 40 mixes of each material (seed 0), put together as the score uses them, have the level-0 PSNR of the
     records (within 0.0001 dB).
  4  The search loop with the squared error as the measure finds the same ASTC mix size as the rule of the headline
     tables (scripts/astc_layouts_report.py).

WHAT I EXPECT (guesses, written before the run): STOP, nine chances in ten. A between 3.9 and 4.6 MB, N between 48 and 76.
The ASTC rival is smaller than the Basis rival on the GPU on at least 6 of 8. Tiles101 has the smallest one. With an
exposure for each case, A is larger (4.4 to 5.4 MB), Tiles101 changes the most, and the word is STOP too, but closer.
At equal memory v3c has the lower FLIP error on 7 of 8, and Tiles101 is the other one.

THE LIMITS: development materials, one seed. Level 0 only, a flat square, one texel for each pixel. The memory of the
cache mode is arithmetic from sizes that were measured with eight materials in Unity (43.6 and 109.9 MB). ASTC has the
same block size on every mip level and no mip streaming. No scene is drawn and no frame time is a result.

Added on 28 Dec 2026 after the run (16 searches, 12:35 to 13:07, one report). The text above and the code did not change
after the first score: results/logs/p44_rule_hash.log has the hash of 12:34 (it is the
  hash of this file in commit 8f01a4c without this note).
  The word: STOP. A is 4.27 MB (1.74 times the v3c file at the mean, 1.62 at the median; by PSNR 2.57 and 2.61 on the
  same eight). N is 58. With an exposure for each case: 4.47 MB and 51. Without any one material: 45 to 86.
  At equal memory, the file alone and no cache, v3c has the lower FLIP error on 7 of 8 (8 of 8 with an exposure for each case).
  Guesses. Right: the word, A, N, Tiles101 as the smallest, the second picture, equal memory. Wrong: the ASTC rival is
  smaller than the Basis rival on the GPU on 5 of 8, not 6. Two are equal. On the hutong wall it is larger: ASTC with the
  blocks of the Basis rival has 0.0760 and the target is 0.0740.
  Separate code for the light and the maps gives the same score for the eight rivals (within 0.000003).

Changed on 28 Dec 2026 after two reviews (Codex gpt-6.3-astra and Kimi k3.1-pro, both ACCEPT WITH CHANGES, both found 58
with their own code). The rule, the word and the scores did not change. Only the report changed:
  - It checks the order and the end of each saved search, and it says if the word depends on a material with no match.
  - The Basis sizes use the exact block count of all 12 levels, as the ASTC sizes do. They had an estimate for levels 6 to 11.
  - It gives the largest cache with which v3c still needs less memory at 32 materials: 1,400 tiles.
  Two corrections of the text above. The 43.6 and 109.9 MB are sizes COMPUTED from the formats (docs/unity-demo.md). Unity
  MEASURED 47.0 and 129.3 MB, so this model is kind to v3c. And the cache size carries the word: with 1,256 tiles the
  break-even is 29, which is GO. 2,512 is the right size for the scene of the plan, because its view of eight walls wants
  2,336 tiles, and with 1,256 tiles 58% of its pixels are on a coarser level.
  Not in the model: the feedback picture has 3 bits for the material, so more than eight materials need a wider one. One
  more RGBA8 picture is 129,600 bytes. The break-even stays 58.

Usage, from the repo root (Mac):
  p44_astc_flip.py check                        the four checks
  p44_astc_flip.py scan PICTURE [MATERIAL ...]  PICTURE: pooled (the rule) or each (the second picture)
  p44_astc_flip.py report                       results/astc_flip.json, results/figures/astc_flip_table.md and the word
"""
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [".", os.path.join(os.path.dirname(HERE), "scripts"), HERE]

import p39_flip as p39  # noqa: E402
from astc_layouts_report import LAYOUTS, mixes_of, rules  # noqa: E402

SIZE, SLOT = 2048, 66 * 66 * 8
V3C_FILE, FLOAT_WEIGHTS, FIXED_TILES, PAGE_TABLE, FEEDBACK = 2449472, 33376, 7, 8832, 190000
V = V3C_FILE + FLOAT_WEIGHTS + FIXED_TILES * SLOT + PAGE_TABLE
TILES, CACHES, GATE, COUNTS = 2512, (628, 1256, 2512, 4586), 32, (30, 32, 64)
PICTURES = ("pooled", "each")
BAND = p39.EQUAL_BAND
# map -> channels of the decoded RGBA (the images of experiments/p18_astc_layouts.py)
PLACE = {"color": {(0, 1, 2): (0, 1, 2)}, "normal": {(3, 4, 5): (0, 1, 2)}, "packed_rg0": {(7,): (0,), (6,): (1,)},
         "packed_la": {(7,): (0,), (6,): (1,)}, "color_ao": {(0, 1, 2): (0, 1, 2), (7,): (3,)},
         "color_rough": {(0, 1, 2): (0, 1, 2), (6,): (3,)}, "nxy_rough": {(3, 4): (0, 1), (6,): (2,)},
         "nxy_ao": {(3, 4): (0, 1), (7,): (2,)}, "nxy_rough_ao": {(3, 4): (0, 1), (6,): (2,), (7,): (3,)}}


# ---- arithmetic (tests/test_p44.py) ------------------------------------------------------------------------------------
def cache_bytes(tiles):
    return tiles * SLOT + FEEDBACK


def break_even(astc, tiles=TILES):
    """The smallest whole number of materials with ASTC above v3c plus the cache. None: never."""
    return math.floor(cache_bytes(tiles) / (astc - V)) + 1 if astc > V else None


def ratio_at(n, astc, tiles=TILES):
    return n * astc / (n * V + cache_bytes(tiles))


def to_bytes(chain_bpp):
    return chain_bpp * SIZE * SIZE / 8


def word_of(n):
    return "GO" if n is not None and n <= GATE else "STOP"


def depends(word, unmatched):
    """A material with no match counts with its largest mix, a lower limit. A larger size can turn STOP into GO, never GO into STOP."""
    return bool(unmatched) and word == "STOP"


def most_tiles(n, astc):
    """The largest cache with which ASTC still needs more memory than v3c at n materials."""
    return max(0, math.ceil((n * (astc - V) - FEEDBACK) / SLOT) - 1)


def check_saved(found, order, down, budget):
    """The lines of an ended search: each mix in its place, the first match is the first, and the end is where it must be."""
    head, rest = found[0], found[1:]
    whole = lambda r: len(r["errors"]) == 5  # noqa: E731
    for k, r in enumerate(rest):
        assert r["pos"] == k and r["mix"] == int(order[k]) and abs(r["down"] - float(down[order[k]])) <= 1e-12, (head["material"], k)
        assert whole(r) or sum(r["errors"]) > 5 * head["score"], "mix %d of %s was left too early" % (r["mix"], head["material"])
        assert ("end" in r) == (k == len(rest) - 1), (head["material"], k)
    hits = [k for k, r in enumerate(rest) if whole(r) and sum(r["errors"]) / 5 <= head["score"]]
    firsts = [k for k, r in enumerate(rest) if r.get("first")]
    assert firsts == hits[:1], (head["material"], firsts, hits[:1])
    assert rest[-1]["end"] == ("match" if hits else "no match") and (hits or len(rest) == len(order)), head["material"]
    assert len(rest) == len(order) or float(down[order[len(rest)]]) > budget, head["material"]


# ---- ASTC: the kept decodes and the mixes ------------------------------------------------------------------------------
def astc_records():
    return {(r["material"], r["texture"], r["block"]): r for r in p39.lines("results/astc_layout_runs.jsonl")}


class Mixes:
    def __init__(self, material, records):
        self.material, self.all, self.kept = material, mixes_of(records, material), {}
        assert len(self.all) == 540, "%s has %d mixes" % (material, len(self.all))
        self.down = np.array([m["chain_bpp"] for m in self.all])
        self.psnr = np.array([m["psnr"][0] for m in self.all])
        self.order = np.lexsort((-self.psnr, self.down))                          # by size; equal sizes: the higher PSNR first

    def label(self, i):
        return "%s: %s" % (self.all[i]["layout"], " ".join(self.all[i]["mix"]))

    def path(self, texture, block, end="_dec.png"):
        return "runs_cache/astc_layouts_%s/level0/%s_%s%s" % (self.material, texture, block, end)

    def decoded(self, texture, block):
        key = (texture, block)
        if key not in self.kept:
            if len(self.kept) >= 24:
                self.kept.pop(next(iter(self.kept)))
            self.kept[key] = np.asarray(Image.open(self.path(*key)).convert("RGBA"), np.uint8)
        return self.kept[key]

    def maps(self, i):
        from p18_astc_layouts import rebuild_z
        out, z = np.zeros((SIZE, SIZE, 8), np.uint8), False
        for texture, block in zip(LAYOUTS[self.all[i]["layout"]], self.all[i]["mix"]):
            d = self.decoded(texture, block)
            for slots, channels in PLACE[texture].items():
                out[..., list(slots)] = d[..., list(channels)]
            z = z or texture == "normal"                                          # astcenc -normal has rebuilt Z
        if not z:
            out[..., 5] = rebuild_z(out[..., 3], out[..., 4])
        return out


# ---- the two pictures --------------------------------------------------------------------------------------------------
class Scene:
    """The five pictures of P39. picture "pooled": its one exposure. "each": an exposure for each case."""

    def __init__(self, ref_maps, picture):
        inputs = p39.shading(ref_maps)
        n = range(len(p39.CASES))
        if picture == "pooled":
            self.scales = [p39.exposure(inputs)] * len(p39.CASES)
        else:
            lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
            self.scales = [1.0 / float(np.percentile(p39.lit(inputs, k) @ lum, p39.PERCENTILE)) for k in n]
        both = [p39.shown(p39.lit(inputs, k), self.scales[k]) for k in n]
        self.pictures, self.clipped = [b[0] for b in both], [b[1] for b in both]

    def errors(self, maps, stop_above=float("inf")):
        inputs, out = p39.shading(maps), []
        for k in range(len(p39.CASES)):
            out.append(p39.flip(self.pictures[k], p39.shown(p39.lit(inputs, k), self.scales[k])[0]))
            if sum(out) > stop_above:
                break
        return out


def stored_target(material):
    return p39.whole_lines("results/flip/dev/%s.jsonl" % material)[0]


# ---- the checks --------------------------------------------------------------------------------------------------------
def check_one(material):
    from ntc import metrics
    from p18_astc_layouts import HEADER_BYTES, TEXTURES
    records = astc_records()
    folder, rec, _ = p39.materials()[material]
    ref, mixes = p39.reference(material)[0], Mixes(material, records)
    n = 0
    for (m, texture, block), r in records.items():                                # check 1
        if m != material:
            continue
        got = TEXTURES[texture][5](ref, mixes.decoded(texture, block))
        bits = (os.path.getsize(mixes.path(texture, block, ".astc")) - HEADER_BYTES) * 8
        assert bits == r["bits"][0] and all(abs(got[k] - r["mse"][k][0]) <= 1e-9 for k in r["mse"]), (material, texture, block)
        n += 1
    assert n == 54, n
    ours, _ = p39.decode_v3c(folder, rec, ref)                                    # check 2
    again, was = Scene(ref, "pooled").errors(ours), stored_target(material)
    assert was["source_run"] == rec["run_id"]
    gap = max(abs(a - b) for a, b in zip(again, was["errors"]))
    assert len(again) == 5 and gap <= 1e-6, (material, again, was["errors"])
    worst = 0.0                                                                   # check 3
    for i in np.random.default_rng(0).choice(540, 40, replace=False):
        worst = max(worst, abs(metrics.psnr(ref, mixes.maps(int(i))) - mixes.psnr[i]))
    assert worst <= 1e-4, (material, worst)
    rows = []                                                                     # check 4
    levels = [lv["psnr_all"] for lv in rec["mips"]][:6]
    p39.search(mixes.order, mixes.down, rec["bpp"] * BAND, lambda i, stop: [10 ** (-mixes.psnr[i] / 10)], 10 ** (-levels[0] / 10), 1, [], rows.append)
    first, want = next(r for r in rows if r.get("first")), rules(mixes.all, rec["bpp"], levels)["enough"]
    assert abs(first["down"] - want["chain_bpp"]) <= 1e-9, (material, first, want)
    return "%-18s checks passed: 54 decodes, v3c errors within %.1e, 40 mixes within %.6f dB, equal PSNR %.3f MB" % (
        material, gap, worst, to_bytes(first["down"]) / 1e6)


def check():
    import multiprocessing as mp
    with mp.Pool(8) as pool:
        for text in pool.imap(check_one, list(p39.materials())):
            print(text, flush=True)
    print("ALL CHECKS PASSED", flush=True)


# ---- the search --------------------------------------------------------------------------------------------------------
def out_path(picture, material):
    return "results/flip_astc/%s/%s.jsonl" % (picture, material)


def scan(picture, names):
    assert picture in PICTURES, picture
    records, todo = astc_records(), p39.materials()
    for material in names or list(todo):
        path = out_path(picture, material)
        if p39.whole_lines(path) and p39.whole_lines(path)[-1].get("end"):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        folder, rec, _ = todo[material]
        ref, mixes = p39.reference(material)[0], Mixes(material, records)
        scene = Scene(ref, picture)
        head = {"what": "target", "material": material, "picture": picture, "source": folder, "source_run": rec["run_id"], "bpp": rec["bpp"],
                "mixes": len(mixes.order), "rule": p39.RULE}
        rows = p39.read_search(path, head, mixes.order, mixes.down)
        if not rows:
            errors = stored_target(material)["errors"] if picture == "pooled" else scene.errors(p39.decode_v3c(folder, rec, ref)[0])
            head.update({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "errors": errors, "score": sum(errors) / 5, "scale": scene.scales, "clipped": scene.clipped})
            with open(path, "a") as f:
                f.write(json.dumps(head) + "\n")
            rows = [head]
        head = rows[0]
        print("%s %s: target %.6f, %d lines done" % (picture, material, head["score"], len(rows) - 1), flush=True)
        with open(path, "a") as f:
            def write(line):
                f.write(json.dumps(line) + "\n")
                f.flush()
                if line["pos"] % 50 == 0 or "first" in line or "end" in line:
                    print("  %s %s %4d  %.2f MB  %d cases%s%s" % (picture, material, line["pos"], to_bytes(line["down"]) / 1e6, len(line["errors"]),
                                                                  "  FIRST MATCH" if "first" in line else "", "  END" if "end" in line else ""), flush=True)
            p39.search(mixes.order, mixes.down, head["bpp"] * BAND, lambda i, stop: scene.errors(mixes.maps(i), stop_above=stop), head["score"], 5, rows[1:],
                       write, more=lambda i: {"label": mixes.label(i), "psnr": float(mixes.psnr[i])})


# ---- the report --------------------------------------------------------------------------------------------------------
def report():
    import re
    from astc_layouts_report import chain_bpp, mean, med
    records, rows = astc_records(), {}
    for material, (_, rec, _) in p39.materials().items():
        mixes = Mixes(material, records)
        same = rules(mixes.all, rec["bpp"], [lv["psnr_all"] for lv in rec["mips"]][:6])["enough"]
        row = {"v3c_bytes": rec["bytes"], "v3c_psnr": rec["mips"][0]["psnr_all"], "psnr": {"bytes": to_bytes(same["chain_bpp"]), "label": same["layout"] + ": " + " ".join(same["mix"])}}
        basis = next(r for r in p39.whole_lines("results/flip/dev/%s.jsonl" % material) if r.get("first"))
        row["basis_gpu_bytes"] = to_bytes(chain_bpp(re.findall(r"\d+x\d+", basis["label"]), SIZE))
        for picture in PICTURES:
            found = p39.whole_lines(out_path(picture, material))
            if not found or not found[-1].get("end"):
                raise SystemExit("NOT COMPLETE, nothing is written: %s %s" % (picture, material))
            head = found[0]
            check_saved(found, mixes.order, mixes.down, head["bpp"] * BAND)
            fig = p39.figures_of(head["score"], head["bpp"], found[1:], 5, float(mixes.down.max()))
            loose = fig["by_tolerance"][0.001]
            row[picture] = {"target": head["score"], "match": fig["match"], "bytes": to_bytes(fig["figure"] * head["bpp"]),
                            "label": fig["first"]["label"] if fig["match"] else None, "psnr": fig["first"]["psnr"] if fig["match"] else None,
                            "bytes_0.001": to_bytes((loose or fig["figure"]) * head["bpp"]), "equal_memory_score": fig["equal"], "scored": len(found) - 1,
                            "scale": head["scale"], "clipped": head["clipped"]}
        rows[material] = row
    columns = {"PSNR of the maps": lambda r: r["psnr"]["bytes"], "FLIP, the rule": lambda r: r["pooled"]["bytes"],
               "FLIP, 0.001 more error": lambda r: r["pooled"]["bytes_0.001"], "FLIP, an exposure for each case": lambda r: r["each"]["bytes"]}
    sums = {}
    for key, of in columns.items():
        v = {m: of(r) for m, r in rows.items()}
        a = mean(list(v.values()))
        sums[key] = {"mean": a, "median": med(list(v.values())), "break_even": {t: break_even(a, t) for t in CACHES}, "ratio": {n: ratio_at(n, a) for n in COUNTS},
                     "without": {m: break_even(mean([x for k, x in v.items() if k != m])) for m in v}}
    n = sums["FLIP, the rule"]["break_even"][TILES]
    word, unmatched = word_of(n), [m for m, r in rows.items() if not r["pooled"]["match"]]
    show = lambda b: "never" if b is None else str(b)  # noqa: E731
    mb = lambda b: "%.2f MB" % (b / 1e6)  # noqa: E731
    out = ["# ASTC against v3c by FLIP of the lit picture: GPU memory and the break-even of the texel cache (P44, stage 0)", "",
           "Eight development materials, one seed, level 0 scored, whole chains counted. ASTC: 540 mixes for each material, `-exhaustive`.",
           "The rule, the picture and the checks: `experiments/p44_astc_flip.py`. Records: `results/flip_astc/`.", "",
           "**The word of the rule: %s.** ASTC with the same lit picture takes %s at the mean, v3c takes %s for each material and %s for a cache of %d tiles." % (
               word, mb(sums["FLIP, the rule"]["mean"]), mb(V), mb(cache_bytes(TILES)), TILES),
           "ASTC needs more memory from %s materials on. The gate is %d." % (show(n), GATE),
           "The cache size carries this number: at %d materials v3c needs less memory only with a cache of at most %d tiles." % (
               GATE, most_tiles(GATE, sums["FLIP, the rule"]["mean"])), "",
           "Score = the mean FLIP error of five light cases on level 0. The sizes count all 12 levels. The cache mode is computed, not measured.", ""]
    if unmatched:
        out += ["No ASTC mix matches v3c on: %s. Their largest mix counts, so the mean is a lower limit. The word %s on it." % (
            ", ".join(unmatched), "DEPENDS" if depends(word, unmatched) else "does not depend"), ""]
    out += ["| ASTC chosen by | mean size | median size | " + " | ".join("break-even, %d tiles" % t for t in CACHES) + " | " + " | ".join("ASTC / v3c, %d materials, %d tiles" % (k, TILES) for k in COUNTS)
            + " | break-even without one material |", "|" + "---|" * (4 + len(CACHES) + len(COUNTS))]
    for key, s in sums.items():
        left = [x if x is not None else float("inf") for x in s["without"].values()]
        out.append("| %s | %s | %s | %s | %s | %s to %s |" % (key, mb(s["mean"]), mb(s["median"]), " | ".join(show(s["break_even"][t]) for t in CACHES),
                                                             " | ".join("%.2fx" % s["ratio"][k] for k in COUNTS), min(left), max(left)))
    out += ["", "| material | v3c PSNR | ASTC by PSNR | ASTC by FLIP | / v3c file | its mix | its PSNR | Basis rival of P39 on the GPU | FLIP: v3c / best ASTC at equal memory | ASTC by FLIP, exposure for each case | FLIP there: v3c / best ASTC at equal memory |",
            "|" + "---|" * 11]
    pair = lambda p: "%.4f / %s" % (p["target"], "none" if p["equal_memory_score"] is None else "%.4f" % p["equal_memory_score"])  # noqa: E731
    for m, r in rows.items():
        p, e = r["pooled"], r["each"]
        out.append("| %s | %.2f dB | %s | %s%s | %.2fx | %s | %s | %s | %s | %s%s | %s |" % (
            p39.name(m), r["v3c_psnr"], mb(r["psnr"]["bytes"]), "" if p["match"] else "above ", mb(p["bytes"]), p["bytes"] / r["v3c_bytes"], p["label"] or "-",
            "%.2f dB" % p["psnr"] if p["match"] else "-", mb(r["basis_gpu_bytes"]), pair(p), "" if e["match"] else "above ", mb(e["bytes"]), pair(e)))
    text = "\n".join(out) + "\n"
    json.dump({"word": word, "break_even": n, "V": V, "cache": cache_bytes(TILES), "summary": sums, "materials": rows}, open("results/astc_flip.json", "w"), indent=1)
    open("results/figures/astc_flip_table.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    what, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if what == "check":
        check()
    elif what == "scan" and rest:
        scan(rest[0], rest[1:])
    elif what == "report":
        report()
    else:
        raise SystemExit(__doc__)
