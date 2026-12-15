"""P39: the file of v3c against Basis Universal again, scored on a rendered picture with FLIP and not with the PSNR of the maps.

Why: the direction of 15 Dec is codec A on Apple devices with its decoder at run time. One claim carries it: the file
is smaller than a Basis Universal download of the same quality (2.20 times at the median on 30 held-out materials for
v3, P32; 2.09 on the eight development materials for v3c, P37). "The same quality" was the PSNR of the eight stored
channels. The README names the threat: the lossy step of Basis is made for a perceptual measure, and a normal map and
a roughness map are data for lighting, not pictures. Here the quality is the picture that a player sees: level 0 of
the material, lit, compared with the same render of the uncompressed maps by FLIP (Andersson et al. 2020, NVIDIA).
The plan was made on 15 Dec 2026 by two planners (Claude, and Codex with the model gpt-6.3-astra); the search without
pruning, the fifth case and the pooled exposure are from the second planner.
CPU only, on the Mac. No time is a result.

Two tests with one rule:
  A    SET=dev (default): the eight development materials of P37, the v3c files of P36c (out/p36c_<key>_v3c, seed 0,
       records p0012 to p0035 in results/runs_pod.jsonl). Their Basis records exist (P32, P37): 162 for each.
  A2   SET=holdout3: the 30 materials of textures/holdout3/selection.json, the held-out set of the clean test of v3c
       (P31), seed 0, the files of that test (out/p31_<key>_v3c, records in results/runs_pc.jsonl). They have no Basis
       record yet: `decodes` makes the 4,860 records with the settings of P32. A2 runs only if A says OPEN, with this
       file not changed (a change after A is a dated note here, and it cannot touch the rule).
       If a file of P31 is not there: it is trained again with `compress.py --recipe v3c`, seed 0, and it counts only if
       its level 0 is within 0.15 dB of the record of P31 (P36c: the same recipe on another GPU moved by -0.02 to +0.11 dB).
       Its own level 0 is then the value the check uses. v3 files are not used in their place.

THE PICTURE, all fixed here before the first record.
  Maps: 8 bits, level 0, 2048x2048, 1 texel = 1 pixel, a flat square with its normal along +Z.
    color      sRGB to linear.
    normal     v = c / 255 * 2 - 1 for X, Y, Z, then made unit length. Basis textures hold X and Y only: Z is rebuilt in
               8 bits first (rebuild_z of P18, as every table of the repo). The v3c file gives X, Y and Z.
    roughness  r = max(c / 255, 0.045), alpha = r * r.
    AO         on the ambient term only.
  Light: out = color * (0.1 * AO + n.l) + pi * D * V * F * n.l, with n.l clipped at 0, the GGX D, the
    height-correlated Smith V, the Schlick F with F0 = 0.04, no metal. (A directional light of radiance pi.)
  Five cases, equal weight. Angles from the normal; azimuth from +X toward +Y:
    1  light 30, azimuth 0, view along the normal
    2  light 75, azimuth 0, view along the normal
    3  light 75, azimuth 120, view along the normal
    4  light 75, azimuth 240, view along the normal
    5  light 60, azimuth 0, and view 60, azimuth 180: the mirror direction, so the highlight is on the flat surface and
       the roughness map is tested. The view vector is for the shading only; the texel grid does not move.
  Exposure: one scale for a material: 1 / the 99th percentile of the luminance (0.2126, 0.7152, 0.0722) of the five
    renders of the uncompressed maps, pooled. Then clip at 1, linear to sRGB, 8 bits. The clipped share is reported.
  Score of a set of maps: the mean over the five cases of the mean FLIP error of its picture against the picture of
    the uncompressed maps. FLIP: the package flip-evaluator 1.7 (the reference code, C++), LDR, its default viewing
    condition (67.02 pixels per degree).

THE RULE, written on 15 Dec 2026 before the first Basis decode is kept and before any FLIP score of a Basis mix or
of a v3c file. (FLIP ran before this on made-up images only: a timing pilot.)
  Target T of a material = the score of the direct decode of its v3c file (PyTorch, level 0, 8 bits).
  The rival = the Basis mix with the smallest download whose score is at most T. Exact: no tolerance. Basis gets the
    five layouts, the six block sizes and the three qualities of P32 (12,636 mixes for a material), with no limit on
    GPU memory. The download of a mix is the measure of P32 (chain bpp of its .ktx2 files).
  The search is exact: the mixes in the order of their download (equal downloads: the higher PSNR first), each one
    scored, stop at the first with a score at most T. A mix is left when the sum of its FLIP errors over the cases
    done is above what a match can have (the errors are not negative). No mix is dropped by its PSNR.
  The figure of a material = the download of the rival / the download of the v3c file (chain bpp of its record, as P37).
    If no mix has a score at most T, the material has no figure: it is reported apart, it counts as "above 1", and
    for the median it is the largest download of a mix / the v3c download (a lower limit).
  Primary outcome: the median of the figure over the materials, and the count of materials above 1.
    OPEN    median at least 1.50, and above 1 on at least 6 of 8 (A) or 23 of 30 (A2).
    CLOSED  median below 1.20.
    SMALL   every other case (also a median of at least 1.50 with fewer materials above 1).
  After A: OPEN = A2 runs. SMALL or CLOSED = no A2, no cache test, no scene; Henry decides.
  After A2: OPEN = the cache test on the phone is next. A pass on A alone is no claim on new materials.
  Also reported, whatever they show: the figure with 0.0001 and with 0.001 more allowed error; the score at equal
    download (the best Basis mix that is at most 1.01 times the v3c download, against T); for the v3c file and its
    rival: each case by itself, the score at 94.82 pixels per degree (a phone at 30 cm), the PSNR of the five
    pictures, and FLIP of the color map alone. These last four are for the mixes of the primary search: a search with
    one of them as the measure can give another mix.
  The limits: A is development materials, one seed, and can only reject. The lights, the exposure and the viewing
    condition are choices, fixed above. FLIP is a model of a viewer who flips between two pictures; it is not a
    study with people. Mip levels 1 and smaller are not scored.

THE CHECKS (`anchor`), all before a FLIP score of a Basis mix is read:
  1  Each new level-0 Basis decode has the bits and the squared errors of its record of P32 or P37 (bits equal, errors
     within 1e-9). `decodes` stops if not.
  2  The level 0 of each v3c decode is within 0.01 dB of its record (as P37).
  3  The maps of a mix, put together from the kept decodes by the code that the render uses, have the level-0 PSNR
     that the records give for that mix (within 0.0001 dB): 40 mixes of each material, drawn with seed 0, and the mix
     that P37 chose.
  4  The search code of this file with the PSNR of the records as the measure gives the "file itself" figure of P37
     for each of the eight (within 0.01), and their median is 2.09.

WHAT I EXPECT for A (guesses, written before the run). The median figure is below the 2.09 of PSNR: 1.3 to 1.9, so
SMALL or OPEN, and I think OPEN is a little less likely than SMALL. Above 1 on 7 or 8 of 8. The lossy Basis settings
(q75, q50) are in the rival mix of at least 5 of 8. WoodFloor051 has the lowest figure. The clipped share is under 2%.
At equal download v3c has the lower FLIP error on at least 6 of 8.

Usage, from the repo root (Mac):
  p39_flip.py pilot [WORKERS ...]    the time for one mix with 1, 2, 4, 8 workers, on made-up maps (no record)
  p39_flip.py decodes [MATERIAL ...] the level-0 Basis decodes (runs_cache/p39_basis), checked against the records;
                                     for a material with no Basis record: also the records (results/basis_runs_p39_<PART>.jsonl)
  p39_flip.py anchor                 the four checks
  p39_flip.py scan [MATERIAL ...]    the target and the search of each material (results/flip/<SET>/<material>.jsonl);
                                     a search that stopped goes on from its last line
  p39_flip.py extras                 the secondary scores of the v3c file and of its rival
  p39_flip.py report                 the table and the word of the rule; writes results/figures/flip_table[_holdout3].md
Env: SET (dev or holdout3), PART (a tag for the Basis record file of `decodes`).
"""
import glob
import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ".")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
sys.path.insert(0, HERE)

SET = os.environ.get("SET", "dev")
CASES = ((30, 0, 0, 0), (75, 0, 0, 0), (75, 120, 0, 0), (75, 240, 0, 0), (60, 0, 60, 180))   # light angle, azimuth; view angle, azimuth
AMBIENT, F0, MIN_ROUGH, PERCENTILE = 0.1, 0.04, 0.045, 99.0
PPD_PHONE, TOLERANCES, EQUAL_BAND = 94.82, (0.0, 0.0001, 0.001), 1.01
LIMITS = {"open": 1.5, "small": 1.2, "open_count": {"dev": 6, "holdout3": 23}, "level0_same": 0.01, "retrain_same": 0.15}
CACHE = "runs_cache/p39_basis"
lines = lambda path: [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []  # noqa: E731
name = lambda m: {"hutong_wall": "Hutong wall", "standin_bricks": "Bricks059"}.get(m, m.replace("acg_", "").capitalize())  # noqa: E731


# ---- the materials of a set, their v3c files and records ---------------------------------------------------------------
def materials():
    """{material: (folder of the v3c file, its record)} in the order of the set."""
    if SET == "dev":
        import p37_transcode as p37
        return {m: (p37.folder_of(m), p37.record_of(m)) for m in p37.KEYS}
    picks = {"acg_" + p.lower() for p in json.load(open("textures/holdout3/selection.json"))["picks"]}
    recs = [r for r in lines("results/runs_pc.jsonl") if r.get("name", "").startswith("p31_") and r["name"].endswith("_v3c")
            and r.get("seed") == 0 and r["material"] in picks]
    out = {r["material"]: ("out/" + r["name"], r) for r in recs}
    assert len(out) == 30, "30 records of P31 expected, got %d" % len(out)
    return dict(sorted(out.items()))


def reference(material):
    from ntc.mips import build_mips
    from ntc.run import get_material
    return build_mips(get_material("textures/%s/material.json" % material, None))


# ---- the picture -------------------------------------------------------------------------------------------------------
def unit(angle, azimuth):
    a, z = math.radians(angle), math.radians(azimuth)
    return np.array([math.sin(a) * math.cos(z), math.sin(a) * math.sin(z), math.cos(a)], np.float32)


def shading(maps):
    """The inputs of the light from 8-bit maps (H, W, 8): linear color, unit normal, alpha squared, AO."""
    c = maps[..., 0:3].astype(np.float32) / 255.0
    color = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    n = maps[..., 3:6].astype(np.float32) / 255.0 * 2.0 - 1.0
    n /= np.maximum(np.sqrt((n * n).sum(-1, keepdims=True)), 1e-6)
    r = np.maximum(maps[..., 6].astype(np.float32) / 255.0, MIN_ROUGH)
    a2 = (r * r) ** 2
    return color, n, a2, maps[..., 7].astype(np.float32) / 255.0


def lit(inputs, case):
    """One case: the linear picture (H, W, 3), before the exposure."""
    color, n, a2, ao = inputs
    la, lz, va, vz = CASES[case]
    l, v = unit(la, lz), unit(va, vz)
    h = (l + v) / np.linalg.norm(l + v)
    nl, nv, nh = np.clip(n @ l, 0.0, 1.0), np.clip(n @ v, 1e-4, 1.0), np.clip(n @ h, 0.0, 1.0)
    d = a2 / (math.pi * (nh * nh * (a2 - 1.0) + 1.0) ** 2)
    vis = 0.5 / np.maximum(nl * np.sqrt(nv * nv * (1.0 - a2) + a2) + nv * np.sqrt(nl * nl * (1.0 - a2) + a2), 1e-6)
    f = F0 + (1.0 - F0) * (1.0 - float(v @ h)) ** 5
    return color * (AMBIENT * ao + nl)[..., None] + (math.pi * f * d * vis * nl)[..., None]


def shown(linear, scale):
    """The picture as it is shown: exposure, clip, sRGB, 8 bits. Returns values in 0..1 (float32) and the clipped share."""
    x = linear * scale
    clipped = float((x.max(-1) > 1.0).mean())
    x = np.clip(x, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return (np.round(s * 255.0) / 255.0).astype(np.float32), clipped


def exposure(inputs):
    y = np.concatenate([(lit(inputs, k) @ np.array([0.2126, 0.7152, 0.0722], np.float32)).ravel() for k in range(len(CASES))])
    return 1.0 / float(np.percentile(y, PERCENTILE))


def flip(ref, test, ppd=None):
    import flip_evaluator
    _, mean, _ = flip_evaluator.evaluate(np.ascontiguousarray(ref), np.ascontiguousarray(test), "LDR", inputsRGB=True, applyMagma=False,
                                         computeMeanError=True, parameters={"ppd": ppd} if ppd else {})
    return float(mean)


class Scene:
    """The uncompressed maps of a material, their five pictures, and the score of other maps against them."""

    def __init__(self, ref_maps):
        inputs = shading(ref_maps)
        self.scale = exposure(inputs)
        both = [shown(lit(inputs, k), self.scale) for k in range(len(CASES))]
        self.pictures, self.clipped = [b[0] for b in both], [b[1] for b in both]

    def errors(self, maps, stop_above=float("inf"), ppd=None):
        """FLIP of each case, in order. Stops when the sum is above stop_above (then the list is shorter than five)."""
        inputs, out = shading(maps), []
        for k in range(len(CASES)):
            out.append(flip(self.pictures[k], shown(lit(inputs, k), self.scale)[0], ppd))
            if sum(out) > stop_above:
                break
        return out


# ---- Basis: the kept decodes, the mixes --------------------------------------------------------------------------------
def decode_path(material, texture, block, quality):
    return os.path.join(CACHE, material, "%s_%s_q%d.npy" % (texture, block, quality))


def decodes(names):
    """The level-0 decode of every Basis setting, kept. With a record: level 0 only, checked against it. With none: the
    six levels as experiments/p32_basis.py makes them, and the record is written (to the file of PART)."""
    import basis_report
    import p32_basis as p32
    have, _ = basis_report.load()
    version = p32.run([p32.BASISU, "-version"]).splitlines()[0].strip()
    for material in names or list(materials()):
        todo = [(t, b, q) for t in p32.TEXTURES for b in p32.BLOCKS for q in p32.QUALITIES if not os.path.exists(decode_path(material, t, b, q))]
        if not todo:
            continue
        mips = reference(material)
        size, work = mips[0].shape[0], "runs_cache/p39_work_%s_%d" % (material, os.getpid())
        os.makedirs(os.path.join(CACHE, material), exist_ok=True)
        for texture, block, quality in todo:
            image_of, srgb, errors = p32.TEXTURES[texture]
            rec, t0 = have.get((material, texture, block, quality)), time.time()
            bits, astc_bits, mse, level0 = [], [], {}, None
            for k in range(1 if rec else p32.LEVELS):
                d, b, a = p32.roundtrip(image_of(mips[k]), block, quality, srgb, work)
                level0 = d if k == 0 else level0
                bits.append(b)
                astc_bits.append(a)
                for key, v in errors(mips[k], d).items():
                    mse.setdefault(key, []).append(v)
            if rec:
                same = rec["bits"][0] == bits[0] and all(abs(rec["mse"][key][0] - mse[key][0]) <= 1e-9 for key in mse)
                assert same, "the new decode of %s %s %s q%d is not the decode of its record %s" % (material, texture, block, quality, rec["run_id"])
            else:
                assert p32.PART, "set PART: this material has no Basis record, and the new records need their own file"
                with open(p32.OUT, "a", newline="\n") as f:
                    n = sum(1 for _ in open(p32.OUT))
                    f.write(json.dumps({"run_id": "b%s-%05d" % (p32.PART, n + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "basis_xuastc",
                                        "material": material, "resolution": size, "texture": texture, "block": block, "quality": quality,
                                        "effort": p32.EFFORT, "tool": version, "profile": "xuastc_arith", "levels": p32.LEVELS, "bits": bits,
                                        "astc_bits": astc_bits, "mse": mse, "seconds": time.time() - t0}) + "\n")
            tmp = decode_path(material, texture, block, quality) + ".tmp.npy"
            np.save(tmp, level0)
            os.replace(tmp, decode_path(material, texture, block, quality))
            print("%-18s %-13s %-6s q%-3d %5.1f s  %s" % (material, texture, block, quality, time.time() - t0,
                                                          "equal to " + rec["run_id"] if rec else "new record"), flush=True)
        shutil.rmtree(work, ignore_errors=True)


# where the maps are in the decoded RGBA of each texture (experiments/p32_basis.py builds them so): map -> channels
PLACE = {"color": {"color": (0, 1, 2)}, "normal": {"nxy": (0, 3)}, "packed_rg0": {"ao": (0,), "roughness": (1,)},
         "packed_la": {"ao": (0,), "roughness": (3,)}, "color_ao": {"color": (0, 1, 2), "ao": (3,)},
         "color_rough": {"color": (0, 1, 2), "roughness": (3,)}, "nxy_rough": {"nxy": (0, 1), "roughness": (2,)},
         "nxy_ao": {"nxy": (0, 1), "ao": (2,)}, "nxy_rough_ao": {"nxy": (0, 1), "roughness": (2,), "ao": (3,)}}
SLOT = {"color": (0, 1, 2), "nxy": (3, 4), "roughness": (6,), "ao": (7,)}


class Mixes:
    """Every Basis mix of a material (scripts/basis_report.py), and the 8-bit maps of a mix from the kept decodes."""

    def __init__(self, material):
        import basis_report
        from astc_layouts_report import LAYOUTS
        self.material, self.layouts = material, LAYOUTS
        found = basis_report.basis_mixes(basis_report.load()[0], material)
        assert found is not None, "not every Basis record of %s is there" % material
        self.down, self.gpu, self.psnr, self.labels, self.settings = found
        self.order = np.lexsort((-self.psnr, self.down))            # by download; equal downloads: the higher PSNR first
        self.kept = {}

    def label(self, i):
        import basis_report
        return basis_report.name_of(self.labels[i], self.settings)

    def maps(self, i):
        from p18_astc_layouts import rebuild_z
        layout, combo = self.labels[i]
        out = None
        for texture, s in zip(self.layouts[layout], combo):
            key = (texture,) + tuple(self.settings[s])
            if key not in self.kept:
                if len(self.kept) >= 48:
                    self.kept.pop(next(iter(self.kept)))
                self.kept[key] = np.load(decode_path(self.material, *key))
            d = self.kept[key]
            out = np.zeros(d.shape[:2] + (8,), np.uint8) if out is None else out
            for part, channels in PLACE[texture].items():
                out[..., list(SLOT[part])] = d[..., list(channels)]
        out[..., 5] = rebuild_z(out[..., 3], out[..., 4])
        return out


def first_match(order, score_of, target):
    """The exact search: the first mix in the order whose score is at most the target. score_of(i) -> a score, or None
    for a mix that was left before its last case (it is above the target). Returns (position, mix) or None."""
    for pos, i in enumerate(order):
        s = score_of(int(i))
        if s is not None and s <= target:
            return pos, int(i)
    return None


# ---- the target and the search -----------------------------------------------------------------------------------------
def decode_v3c(folder, rec, ref0):
    from v2_shader_bench import load
    from ntc import metrics
    ours = np.asarray(load(folder).decode_level(0), np.uint8)
    level0, want = metrics.psnr(ref0, ours), rec["mips"][0]["psnr_all"]
    assert abs(level0 - want) <= LIMITS["level0_same"], "the decode of %s has %.3f dB, its record %s has %.3f dB" % (folder, level0, rec["run_id"], want)
    return ours, level0


def out_path(material):
    return "results/flip/%s/%s.jsonl" % (SET, material)


def scan(names):
    todo = materials()
    for material in names or list(todo):
        folder, rec = todo[material]
        path, done = out_path(material), lines(out_path(material))
        if done and done[-1].get("end"):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ref = reference(material)[0]
        scene, mixes = Scene(ref), Mixes(material)
        if not done:
            ours, level0 = decode_v3c(folder, rec, ref)
            errors = scene.errors(ours)
            done = [{"what": "target", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "material": material, "set": SET, "source": folder,
                     "source_run": rec["run_id"], "source_level0": level0, "bpp": rec["bpp"], "errors": errors, "score": sum(errors) / len(errors),
                     "scale": scene.scale, "clipped": scene.clipped, "cases": CASES, "flip": "flip-evaluator 1.7, LDR, default viewing condition",
                     "mixes": len(mixes.order)}]
            open(path, "a", newline="\n").write(json.dumps(done[0]) + "\n")
        head = done[0]
        target, budget, cases = head["score"], head["bpp"] * EQUAL_BAND, len(CASES)
        best_equal = min([sum(r["errors"]) / cases for r in done[1:] if r["down"] <= budget and len(r["errors"]) == cases] + [float("inf")])
        print("%s: target %.6f (%s, %.3f dB, %.3f bpp), %d mixes, %d lines done" % (material, target, head["source_run"], head["source_level0"],
                                                                                 head["bpp"], len(mixes.order), len(done) - 1), flush=True)
        with open(path, "a", newline="\n") as f:
            for pos in range(len(done) - 1, len(mixes.order)):
                i, t0 = int(mixes.order[pos]), time.time()
                down = float(mixes.down[i])
                most = target + max(TOLERANCES)                      # a mix inside the equal-download band is scored as long as it can be the best there
                most = max(most, best_equal) if down <= budget else most
                errors = scene.errors(mixes.maps(i), stop_above=cases * most)
                score = sum(errors) / cases if len(errors) == cases else None
                line = {"pos": pos, "mix": i, "down": down, "errors": errors}
                if score is not None and down <= budget:
                    best_equal = min(best_equal, score)
                if score is not None and score <= target:
                    line.update({"end": "match", "label": mixes.label(i), "gpu": float(mixes.gpu[i]), "psnr": float(mixes.psnr[i])})
                elif pos == len(mixes.order) - 1:
                    line.update({"end": "no match"})
                f.write(json.dumps(line) + "\n")
                f.flush()
                if pos % 200 == 0 or "end" in line:
                    print("  %s %5d  %.3f bpp  %d cases  %s  %.1f s" % (material, pos, down, len(errors),
                                                                      "%.6f" % score if score is not None else "left", time.time() - t0), flush=True)
                if "end" in line:
                    break


def result(material):
    """The figures of one material from its file, or None if its search has not ended."""
    rows = lines(out_path(material))
    if not rows or not rows[-1].get("end"):
        return None
    head, rest, cases = rows[0], rows[1:], len(CASES)
    full = [(r, sum(r["errors"]) / cases) for r in rest if len(r["errors"]) == cases]
    out = {"target": head["score"], "bpp": head["bpp"], "run": head["source_run"], "level0": head["source_level0"], "clipped": max(head["clipped"]),
           "scored": len(rest), "mixes": head["mixes"], "match": rows[-1]["end"] == "match", "last": rows[-1], "by_tolerance": {}}
    for tol in TOLERANCES:
        hit = next((r for r, s in full if s <= head["score"] + tol), None)
        out["by_tolerance"][tol] = hit["down"] / head["bpp"] if hit else None
    out["figure"] = out["by_tolerance"][0.0] if out["match"] else max(r["down"] for r in rest) / head["bpp"]
    inside = [s for r, s in full if r["down"] <= head["bpp"] * EQUAL_BAND]
    out["equal"] = min(inside) if inside else None                   # the best Basis score at equal download (None: every mix there was left)
    return out


def extras():
    from ntc import metrics
    for material, (folder, rec) in materials().items():
        res, path = result(material), out_path(material).replace(".jsonl", "_extras.json")
        if res is None or os.path.exists(path):
            continue
        ref = reference(material)[0]
        scene, mixes = Scene(ref), Mixes(material)
        ours, _ = decode_v3c(folder, rec, ref)
        sets = {"v3c": ours}
        if res["match"]:
            sets["rival"] = mixes.maps(res["last"]["mix"])
        gray = lambda m: m[..., 0:3].astype(np.float32) / 255.0  # noqa: E731  the color map as it is stored (sRGB)
        out = {}
        for key, maps in sets.items():
            inputs = shading(maps)
            pictures = [shown(lit(inputs, k), scene.scale)[0] for k in range(len(CASES))]
            out[key] = {"errors": scene.errors(maps), "errors_phone": scene.errors(maps, ppd=PPD_PHONE),
                        "psnr_pictures": metrics.psnr(np.round(np.stack(scene.pictures) * 255).astype(np.uint8), np.round(np.stack(pictures) * 255).astype(np.uint8)),
                        "flip_color_map": flip(gray(ref), gray(maps)), "psnr_maps": metrics.psnr(ref, maps)}
        json.dump(out, open(path, "w"), indent=1)
        print("%s: %s" % (material, json.dumps(out)[:300]), flush=True)


# ---- the checks --------------------------------------------------------------------------------------------------------
def anchor():
    import basis_report
    from astc_layouts_report import med
    from ntc import metrics
    assert SET == "dev", "check 4 is the figure of P37: run the anchor with SET=dev (checks 1 to 3 of holdout3 run in `decodes` and `scan`)"
    rng, ratios, worst = np.random.default_rng(0), [], 0.0
    for material, (folder, rec) in materials().items():
        mixes, ref = Mixes(material), reference(material)[0]
        missing = [k for k in ((t,) + tuple(s) for t in PLACE for s in mixes.settings) if not os.path.exists(decode_path(material, *k))]
        assert not missing, "%s: %d decodes are not there (run `decodes`)" % (material, len(missing))
        _, level0 = decode_v3c(folder, rec, ref)                                                     # check 2
        want = basis_report.against(basis_report.basis_mixes(basis_report.load()[0], material), rec["bpp"], rec["mips"][0]["psnr_all"])["need"]
        hit = first_match(mixes.order, lambda i: -mixes.psnr[i], -rec["mips"][0]["psnr_all"])    # check 4: PSNR as the measure
        ratio = mixes.down[hit[1]] / rec["bpp"]
        assert abs(ratio - want["ratio"]) <= 0.01, "%s: the search gives %.4f, P37 has %.4f" % (material, ratio, want["ratio"])
        sample = [int(i) for i in rng.choice(len(mixes.order), 40, replace=False)] + [hit[1]]
        for i in sample:                                                                             # check 3
            gap = abs(metrics.psnr(ref, mixes.maps(i)) - mixes.psnr[i])
            worst = max(worst, gap)
            assert gap <= 1e-4, "%s, mix %s: the maps give %.5f dB, the records %.5f dB" % (material, mixes.label(i), metrics.psnr(ref, mixes.maps(i)), mixes.psnr[i])
        ratios.append(ratio)
        print("%-18s v3c level 0 %.3f dB (record %s)  search with PSNR %.4f  P37 %.4f  [%s]" % (material, level0, rec["run_id"], ratio, want["ratio"],
                                                                                              mixes.label(hit[1])), flush=True)
    assert "%.2f" % med(ratios) == "2.09", "the median is %.4f, P37 has 2.09" % med(ratios)
    print("the anchor passed: check 1 ran in `decodes`; check 2 for 8 files; check 3 for %d mixes, largest difference %.6f dB; check 4: median %.4f"
          % (41 * len(ratios), worst, med(ratios)))


def pilot(workers):
    """The time for one mix (five renders and five FLIP calls), with several workers at the same time. Made-up maps: the
    uncompressed maps of the hutong wall, and the same maps with noise. No score here is a result."""
    import multiprocessing as mp
    for n in [int(w) for w in workers] or [1, 2, 4, 8]:
        with mp.Pool(n) as pool:
            t0 = time.time()
            each = pool.map(pilot_worker, range(n))
            wall = time.time() - t0
        print("%d workers: %.2f s for a mix in a worker (mean), %.2f mixes per second in all (wall %.1f s, start included)" % (
            n, sum(each) / n, n / (sum(each) / n), wall), flush=True)


def pilot_worker(seed):
    ref = reference("hutong_wall")[0]
    scene, rng = Scene(ref), np.random.default_rng(seed)
    noisy = np.clip(ref.astype(np.int16) + rng.integers(-6, 7, ref.shape), 0, 255).astype(np.uint8)
    t0 = time.time()
    for _ in range(3):
        scene.errors(noisy)
    return (time.time() - t0) / 3


# ---- the report --------------------------------------------------------------------------------------------------------
def report():
    from astc_layouts_report import med
    todo = materials()
    rows = {m: result(m) for m in todo}
    gaps = [m for m, r in rows.items() if r is None]
    if gaps:
        raise SystemExit("NOT COMPLETE, nothing is written. No end of the search for: " + ", ".join(gaps))
    f = lambda v, form="%.2fx": "no match" if v is None else form % v  # noqa: E731
    out = ["# The v3c file against Basis Universal by FLIP of a rendered picture, %d materials (%s)" % (len(rows), SET), "",
           "Level 0, five lit cases, FLIP (flip-evaluator 1.7, LDR, 67 pixels per degree) against the picture of the uncompressed maps.",
           "The figure = the smallest Basis download whose score is at most the score of the v3c decode / the v3c download.",
           "The rule, the picture and the checks: `experiments/p39_flip.py`. Records: `results/flip/%s/`." % SET, "",
           "| material | v3c: level 0, record | v3c score | figure | with 0.0001 more | with 0.001 more | the rival | its PSNR of the maps | best Basis score at equal download | mixes scored | clipped |",
           "|" + "---|" * 11]
    for m, r in rows.items():
        last = r["last"]
        out.append("| %s | %.2f dB, %s | %.5f | %s | %s | %s | %s | %s | %s | %d of %d | %.2f%% |" % (
            name(m), r["level0"], r["run"], r["target"], ("%.2fx" % r["figure"]) + ("" if r["match"] else " (lower limit, no match)"),
            f(r["by_tolerance"][0.0001]), f(r["by_tolerance"][0.001]), last.get("label", "-"), "%.2f dB" % last["psnr"] if "psnr" in last else "-",
            "%.5f" % r["equal"] if r["equal"] is not None else "above %.5f" % (r["target"] + max(TOLERANCES)), r["scored"], r["mixes"], 100 * r["clipped"]))
    figures = [r["figure"] for r in rows.values()]
    above = sum(1 for r in rows.values() if r["figure"] > 1 or not r["match"])
    median, need = med(figures), LIMITS["open_count"][SET]
    word = "OPEN" if median >= LIMITS["open"] and above >= need else "CLOSED" if median < LIMITS["small"] else "SMALL"
    out += ["", "## The rule", "",
            "Primary outcome: the median figure is **%.2fx**, above 1 on %d of %d materials (the line for the count is %d). The word of the rule: **%s**." % (
                median, above, len(rows), need, word),
            "With 0.0001 more allowed error the median is %s, with 0.001 more it is %s. Materials with no match: %d." % (
                f(med([r["by_tolerance"][0.0001] or r["figure"] for r in rows.values()])), f(med([r["by_tolerance"][0.001] or r["figure"] for r in rows.values()])),
                sum(1 for r in rows.values() if not r["match"])),
            "At equal download (a Basis mix of at most %.2f times the v3c download) v3c has the lower error on %d of %d." % (
                EQUAL_BAND, sum(1 for r in rows.values() if r["equal"] is None or r["equal"] > r["target"]), len(rows))]
    extra = {m: json.load(open(out_path(m).replace(".jsonl", "_extras.json"))) for m in rows if os.path.exists(out_path(m).replace(".jsonl", "_extras.json"))}
    if extra:
        out += ["", "## The v3c file and its rival by other measures (the mixes of the primary search; a search with one of these measures can give another mix)", "",
                "| material | | " + " | ".join("case %d" % (k + 1) for k in range(len(CASES))) + " | score at 94.82 pixels per degree | PSNR of the five pictures | FLIP of the color map | PSNR of the maps |",
                "|" + "---|" * (len(CASES) + 6)]
        for m, e in extra.items():
            for key, v in e.items():
                out.append("| %s | %s | %s | %.5f | %.2f dB | %.5f | %.2f dB |" % (name(m), key, " | ".join("%.5f" % x for x in v["errors"]),
                                                                                 sum(v["errors_phone"]) / len(CASES), v["psnr_pictures"], v["flip_color_map"], v["psnr_maps"]))
    table = "results/figures/flip_table%s.md" % ("" if SET == "dev" else "_" + SET)
    open(table, "w", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("\nwrote " + table)


if __name__ == "__main__":
    what, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if what == "pilot":
        pilot(rest)
    elif what == "decodes":
        decodes(rest)
    elif what == "anchor":
        anchor()
    elif what == "scan":
        scan(rest)
    elif what == "extras":
        extras()
    elif what == "report":
        report()
    else:
        raise SystemExit(__doc__)
