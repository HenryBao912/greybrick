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
       If a file of P31 is not there: it is trained again with `compress.py --recipe v3c --seed 0 --out out/p39_retrain`,
       and it counts only if the level 0 of its record is within 0.15 dB of the record of P31 (P36c: the same recipe on
       another GPU moved by -0.02 to +0.11 dB). Its decode is then checked against its own record, and its own size and
       score are used. If a check fails, A2 stops: no material is left out and no second training run is chosen.
       v3 files are not used in their place.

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
    If no mix has a score at most T, the material has no measured figure. For the word of the rule it counts as
    "above 1" and its place in the median is the largest download of a mix / the v3c download, which is a lower limit
    inside this set of mixes and not a measured rate. The report gives the count of such materials, marks each median
    that has one in it as a limit, gives the median of the matched materials alone, and says if the word depends on them.
  Primary outcome: the median of the figure over the materials, and the count of materials above 1.
    OPEN    median at least 1.50, and above 1 on at least 6 of 8 (A) or 23 of 30 (A2).
    CLOSED  median below 1.20.
    SMALL   every other case (also a median of at least 1.50 with fewer materials above 1).
  After A: OPEN = A2 runs. SMALL or CLOSED = no A2, no cache test, no scene; Henry decides.
  After A2: OPEN = the cache test on the phone is next. SMALL or CLOSED = no cache test and no scene; Henry decides.
  A pass on A alone is no claim on new materials. A material with no match gives the cache test no rival.
  Also reported, whatever they show: the mean of the figure and the ratio of the summed downloads; the figure with
    0.0001 and with 0.001 more allowed error; the score at equal download (the best Basis mix that is at most 1.01
    times the v3c download, the allowance of P32, against T; the search goes on to the end of that band after a
    match); for the v3c file and its rival: each case by itself, the clipped share of each case, the score at 94.82
    pixels per degree (a phone at 30 cm), the PSNR of the five pictures, and FLIP of the color map alone. These last
    are for the mixes of the primary search: a search with one of them as the measure can give another mix.
  The limits: A is development materials, one seed, and can only reject. A2 is one seed and one source of materials
    (ambientCG). The lights, the exposure and the viewing condition are choices, fixed above, and FLIP can reward
    them: another light or exposure can give another figure. The clip at 1 can hide an error in a highlight. A local
    normal that faces away from the view gets no specular light. FLIP is a model of a viewer who flips between two
    pictures; it is not a study with people. Mip levels 1 and smaller are not scored.

THE CHECKS (`anchor`), all before a FLIP score of a Basis mix is read:
  1  Each new level-0 Basis decode has the bits and the squared errors of its record of P32 or P37 (bits equal, errors
     within 1e-9). `decodes` stops if not.
  2  The level 0 of each v3c decode is within 0.01 dB of its record (as P37).
  3  The maps of a mix, put together from the kept decodes by the code that the render uses, have the level-0 PSNR
     that the records give for that mix (within 0.0001 dB): 40 mixes of each material, drawn with seed 0 (and in the
     anchor the mix that the PSNR search chose). `scan` runs this check for each material of both sets before its
     first score.
  4  The one search loop of this file (`search`, the loop that `scan` runs), with the squared error of the records as
     the measure, gives the figures of P37 and P32 for each of the eight: the "file itself" ratio (within 0.01, and
     their median is 2.09) and the best PSNR at equal download (within 0.0001 dB).

WHAT I EXPECT for A (guesses, written before the run). The median figure is below the 2.09 of PSNR: 1.3 to 1.9, so
SMALL or OPEN, and I think OPEN is a little less likely than SMALL. Above 1 on 7 or 8 of 8. The lossy Basis settings
(q75, q50) are in the rival mix of at least 5 of 8. WoodFloor051 has the lowest figure. The clipped share is under 2%.
At equal download v3c has the lower FLIP error on at least 6 of 8.
(Seen after this guess and before any score: on made-up 256x256 crops of the hutong wall the clipped share of the
brightest case was 5% to 7%. The guess stays as it was written.)

Changed on 15 Dec 2026 after the one review of the rule and the code (Codex, gpt-6.3-astra: ACCEPT WITH CHANGES, six
problems, all taken), before the first FLIP score of a Basis mix or of a v3c file. The first text is commit eac6201.
  - The search went on to no mix after a match, so the score at equal download could be wrong. Now it goes on to
    the end of the equal-download band. The first match is kept in its own line.
  - One search loop (`search`) for the anchor and for the test. Check 3 runs for both sets.
  - The replacement of a missing file of P31 is in the code, as the rule says.
  - A material with no match: the report marks the limits and gives the matched materials alone too.
  - The report needs the secondary scores of each material, and gives the mean and the ratio of the summed downloads.
  - A second start checks every line of a stopped search against the mixes, and stops at a line that is not whole.
  - No specular light where the local normal faces away from the view. The clipped share for each case and each set.
  - The rule of the primary outcome, the lines, the picture and the guesses did not change.

Added on 16 Dec 2026 after the run of A (the report ran one time: results/figures/flip_table.md, log
results/logs/p39_report.log). All code was in git before the first score (commit 819e5a5; the first target line has
the time 01:51 on 16 Dec). The anchor passed first: each of the eight figures of P37 again, median 2.0929; check 3
for 328 mixes, largest difference 0.000000 dB; all 1,296 new decodes equal to their records.
  The word of the rule for A: SMALL. Median 1.29x, above 1 on 6 of 8, every material has a match. Mean 1.42x.
  The figures: Tiles101 0.26, WoodFloor051 0.84, Bricks059 1.27, Hutong wall 1.27, Bark012 1.32, Ground054 1.94,
  Rock035 1.97, Fabric061 2.51. With 0.001 more allowed error the median is 1.29x too.
  By the rule: no A2, no cache test and no scene until Henry decides.
  Guesses. Right: SMALL was the more likely word; a lossy Basis setting is in the rival of 5 of 8; at equal download
  v3c has the lower error on 6 of 8. Wrong: the median (1.29, the guess was 1.3 to 1.9); above 1 on 6 (the guess was
  7 or 8); the lowest figure is Tiles101 and not WoodFloor051; the clipped share of the brightest case is 4.7% to
  22.4% (the guess was under 2%).
  Seen in the records, and a limit of this picture: the one pooled exposure. On the two smooth materials the
  highlight of case 5 sets it (scale 0.01 for Tiles101 and 0.31 for WoodFloor051; 4.6 to 8.0 for the hutong wall and
  Rock035), so cases 1 to 4 are near black there and the score is almost the highlight picture alone. In that case
  v3c is worse than its small rival (Tiles101: 0.183 against 0.158; WoodFloor051: 0.072 against 0.058), and these are
  the two materials below 1. The rule fixed this exposure before the run and the result stands as it is. What the
  figure would be with another exposure is not measured.

Usage, from the repo root (Mac):
  p39_flip.py pilot [WORKERS ...]    the time for one mix with 1, 2, 4, 8 workers, on made-up maps (no record)
  p39_flip.py decodes [MATERIAL ...] the level-0 Basis decodes (runs_cache/p39_basis), checked against the records;
                                     for a material with no Basis record: also the records (results/basis_runs_p39_<PART>.jsonl)
  p39_flip.py anchor                 the four checks
  p39_flip.py scan [MATERIAL ...]    the target and the search of each material (results/flip/<SET>/<material>.jsonl);
                                     a search that stopped goes on from its last line
  p39_flip.py extras                 the secondary scores of the v3c file and of its rival
  p39_flip.py report                 the table and the word of the rule; writes results/figures/flip_table[_holdout3].md
Env: SET (dev or holdout3), PART (a tag for the Basis record file of `decodes`), BASIS_THREADS (`decodes`: basisu
     -max_threads, to leave a part of the CPU free; each decode is still compared with its record, so a change of the
     output by the thread count stops the step).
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
CACHE, RETRAIN, RETRAIN_RUNS = "runs_cache/p39_basis", "out/p39_retrain", ("results/runs.jsonl", "results/runs_pod.jsonl", "results/runs_pc.jsonl")
lines = lambda path: [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []  # noqa: E731
name = lambda m: {"hutong_wall": "Hutong wall", "standin_bricks": "Bricks059"}.get(m, m.replace("acg_", "").capitalize())  # noqa: E731


# ---- the materials of a set, their v3c files and records ---------------------------------------------------------------
def materials():
    """{material: (folder of the v3c file, its record, the record of P31 if the file is a replacement)} in the order of the set."""
    if SET == "dev":
        import p37_transcode as p37
        return {m: (p37.folder_of(m), p37.record_of(m), None) for m in p37.KEYS}
    picks = {"acg_" + p.lower() for p in json.load(open("textures/holdout3/selection.json"))["picks"]}
    recs = [r for r in lines("results/runs_pc.jsonl") if r.get("name", "").startswith("p31_") and r["name"].endswith("_v3c")
            and r.get("seed") == 0 and r["material"] in picks]
    assert len(recs) == 30, "30 records of P31 expected, got %d" % len(recs)
    out = {}
    for r in sorted(recs, key=lambda r: r["material"]):
        folder = "out/" + r["name"]
        if os.path.exists(os.path.join(folder, "header.json")):
            out[r["material"]] = (folder, r, None)
            continue
        again = os.path.join(RETRAIN, r["material"] + "_v3c")           # compress.py --recipe v3c --seed 0 --out out/p39_retrain
        new = [x for path in RETRAIN_RUNS for x in lines(path) if x.get("name") == "cli_%s_v3c" % r["material"] and x.get("seed") == 0
               and x.get("material") == r["material"]]
        if not os.path.exists(os.path.join(again, "header.json")) or not new:
            raise SystemExit("A2 stops: %s has no file of P31 (%s) and no replacement (%s with its record)" % (r["material"], folder, again))
        gap = new[-1]["mips"][0]["psnr_all"] - r["mips"][0]["psnr_all"]
        if len(new) != 1 or abs(gap) > LIMITS["retrain_same"]:
            raise SystemExit("A2 stops: the replacement of %s has %d records and is %+.3f dB from the record %s of P31 (the limit is %.2f dB, "
                             "and one training run)" % (r["material"], len(new), gap, r["run_id"], LIMITS["retrain_same"]))
        out[r["material"]] = (again, new[-1], r)
    return out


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
    facing = (n @ v) > 0.0                                         # a local normal that faces away from the view gets no specular light
    nl, nv, nh = np.clip(n @ l, 0.0, 1.0), np.clip(n @ v, 1e-4, 1.0), np.clip(n @ h, 0.0, 1.0)
    d = a2 / (math.pi * (nh * nh * (a2 - 1.0) + 1.0) ** 2)
    vis = 0.5 / np.maximum(nl * np.sqrt(nv * nv * (1.0 - a2) + a2) + nv * np.sqrt(nl * nl * (1.0 - a2) + a2), 1e-6)
    f = F0 + (1.0 - F0) * (1.0 - float(v @ h)) ** 5
    return color * (AMBIENT * ao + nl)[..., None] + (math.pi * f * d * vis * nl * facing)[..., None]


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
    assert math.isfinite(mean) and mean >= 0.0, "FLIP gave %r" % mean
    return float(mean)


class Scene:
    """The uncompressed maps of a material, their five pictures, and the score of other maps against them."""

    def __init__(self, ref_maps):
        inputs = shading(ref_maps)
        self.scale = exposure(inputs)
        both = [shown(lit(inputs, k), self.scale) for k in range(len(CASES))]
        self.pictures, self.clipped = [b[0] for b in both], [b[1] for b in both]

    def errors(self, maps, stop_above=float("inf"), ppd=None, clipped=None):
        """FLIP of each case, in order. Stops when the sum is above stop_above (then the list is shorter than five).
        clipped: a list that gets the clipped share of each picture."""
        inputs, out = shading(maps), []
        for k in range(len(CASES)):
            picture, share = shown(lit(inputs, k), self.scale)
            out.append(flip(self.pictures[k], picture, ppd))
            if clipped is not None:
                clipped.append(share)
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
    if os.environ.get("BASIS_THREADS"):                             # only the encode has many threads
        plain = p32.run
        p32.run = lambda args, cwd=None: plain(args[:1] + ["-max_threads", os.environ["BASIS_THREADS"]] + args[1:]
                                               if args[0] == p32.BASISU and "-effort" in args else args, cwd)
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


def search(order, down, budget, errors_of, target, cases, rows, write, more=lambda i: {}):
    """THE search loop, for the test and for the anchor. order: the mixes by download. errors_of(mix, stop_above) -> the
    errors of the cases done (not negative; fewer than `cases` = the mix was left, its sum is above stop_above).
    rows: the lines that are there from an earlier start; write(line) gets each new line. The line of the first mix
    with a score at most the target has "first"; the last line has "end" ("match" or "no match").
    After the first match the search goes on while the download is inside the budget (the equal-download band), so that
    the best score there is exact. A mix is left early only if it can be neither a match with the largest tolerance
    nor the best of the band."""
    score = lambda r: sum(r["errors"]) / cases if len(r["errors"]) == cases else None  # noqa: E731
    best = min([score(r) for r in rows if r["down"] <= budget and score(r) is not None] + [float("inf")])
    found = any(r.get("first") for r in rows)
    for pos in range(len(rows), len(order)):
        i = int(order[pos])
        d, inside = float(down[i]), float(down[i]) <= budget
        assert inside or not found, "a mix outside the band after the first match: the end was not written"
        most = best if found else max(target + max(TOLERANCES), best) if inside else target + max(TOLERANCES)
        errors = [float(e) for e in errors_of(i, cases * most)]
        assert errors and all(math.isfinite(e) and e >= 0.0 for e in errors), "errors of mix %d: %r" % (i, errors)
        line = {"pos": pos, "mix": i, "down": d, "errors": errors}
        s = score(line)
        if s is not None and inside:
            best = min(best, s)
        if s is not None and s <= target and not found:
            found = True
            line.update({"first": True, **more(i)})
        last = pos == len(order) - 1
        if found and (last or float(down[int(order[pos + 1])]) > budget):
            line["end"] = "match"
        elif last:
            line["end"] = "no match"
        write(line)
        if "end" in line:
            return


def whole_lines(path):
    """The lines of a search file. A line that is not whole stops the program: no line is skipped without a word."""
    if not os.path.exists(path):
        return []
    try:
        return [json.loads(x) for x in open(path).read().split("\n") if x.strip()]
    except ValueError:
        raise SystemExit("%s has a line that is not whole (a stop in the middle of a write). Look at its last line, remove it by hand, "
                         "and start again." % path)


def read_search(path, head, order, down):
    """The lines of a stopped search, checked: the same target line, and each line the mix that the order has there."""
    rows = whole_lines(path)
    if not rows:
        return []
    same = {k: rows[0].get(k) for k in head if k not in ("time", "errors", "score", "clipped", "scale", "source_level0")}
    want = json.loads(json.dumps({k: v for k, v in head.items() if k in same}))
    assert same == want, "%s was made with other settings or another source:\n  file: %s\n  now:  %s" % (path, same, want)
    for k, r in enumerate(rows[1:]):
        ok = r["pos"] == k and r["mix"] == int(order[k]) and abs(r["down"] - float(down[int(order[k])])) <= 1e-12
        assert ok, "%s, line %d: pos %s mix %s is not mix %d of the order" % (path, k + 2, r["pos"], r["mix"], int(order[k]))
    return rows


def check_maps(material, mixes, ref, also=()):
    """Check 3: the maps of 40 mixes (seed 0) from the kept decodes have the level-0 PSNR of the records. Returns the largest gap."""
    from ntc import metrics
    missing = [k for k in ((t,) + tuple(st) for t in PLACE for st in mixes.settings) if not os.path.exists(decode_path(material, *k))]
    assert not missing, "%s: %d decodes are not there (run `decodes`)" % (material, len(missing))
    worst = 0.0
    for i in [int(i) for i in np.random.default_rng(0).choice(len(mixes.order), 40, replace=False)] + list(also):
        got = metrics.psnr(ref, mixes.maps(i))
        worst = max(worst, abs(got - mixes.psnr[i]))
        assert abs(got - mixes.psnr[i]) <= 1e-4, "%s, mix %s: the maps give %.5f dB, the records %.5f dB" % (material, mixes.label(i), got, mixes.psnr[i])
    return worst


# ---- the target and the search -----------------------------------------------------------------------------------------
def decode_v3c(folder, rec, ref0):
    """The level-0 decode of a v3c file, checked against its own record (check 2)."""
    from v2_shader_bench import load
    from ntc import metrics
    ours = np.asarray(load(folder).decode_level(0), np.uint8)
    level0, want = metrics.psnr(ref0, ours), rec["mips"][0]["psnr_all"]
    assert abs(level0 - want) <= LIMITS["level0_same"], "the decode of %s has %.3f dB, its record %s has %.3f dB" % (folder, level0, rec["run_id"], want)
    return ours, level0


def out_path(material):
    return "results/flip/%s/%s.jsonl" % (SET, material)


RULE = {"cases": [list(c) for c in CASES], "ambient": AMBIENT, "f0": F0, "min_rough": MIN_ROUGH, "percentile": PERCENTILE,
        "tolerances": list(TOLERANCES), "equal_band": EQUAL_BAND, "flip": "flip-evaluator 1.7, LDR, default viewing condition"}


def scan(names):
    todo = materials()
    for material in names or list(todo):
        folder, rec, first_rec = todo[material]
        path = out_path(material)
        if whole_lines(path) and whole_lines(path)[-1].get("end"):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ref = reference(material)[0]
        scene, mixes = Scene(ref), Mixes(material)
        worst = check_maps(material, mixes, ref)
        head = {"what": "target", "material": material, "set": SET, "source": folder, "source_run": rec["run_id"], "bpp": rec["bpp"],
                "seed": rec.get("seed"), "mixes": len(mixes.order), "rule": RULE,
                "replaces": None if first_rec is None else {"run": first_rec["run_id"], "level0": first_rec["mips"][0]["psnr_all"], "bpp": first_rec["bpp"],
                                                            "recipe": "v3c, compress.py --recipe v3c --seed 0"}}
        rows = read_search(path, head, mixes.order, mixes.down)
        if not rows:
            ours, level0 = decode_v3c(folder, rec, ref)
            errors = scene.errors(ours)
            head.update({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source_level0": level0, "errors": errors, "score": sum(errors) / len(errors),
                         "scale": scene.scale, "clipped": scene.clipped})
            open(path, "a", newline="\n").write(json.dumps(head) + "\n")
            rows = [head]
        head = rows[0]
        print("%s: target %.6f (%s, %.3f dB, %.3f bpp), %d mixes, %d lines done, check 3 largest gap %.6f dB" % (
            material, head["score"], head["source_run"], head["source_level0"], head["bpp"], len(mixes.order), len(rows) - 1, worst), flush=True)
        with open(path, "a", newline="\n") as f:
            def write(line, t=[time.time()]):
                f.write(json.dumps(line) + "\n")
                f.flush()
                if line["pos"] % 200 == 0 or "first" in line or "end" in line:
                    print("  %s %5d  %.3f bpp  %d cases  %s%s  %.1f s" % (
                        material, line["pos"], line["down"], len(line["errors"]),
                        "%.6f" % (sum(line["errors"]) / len(CASES)) if len(line["errors"]) == len(CASES) else "left",
                        "  FIRST MATCH" if "first" in line else "", time.time() - t[0]), flush=True)
                t[0] = time.time()
            search(mixes.order, mixes.down, head["bpp"] * EQUAL_BAND, lambda i, stop: scene.errors(mixes.maps(i), stop_above=stop),
                   head["score"], len(CASES), rows[1:], write,
                   more=lambda i: {"label": mixes.label(i), "gpu": float(mixes.gpu[i]), "psnr": float(mixes.psnr[i])})


def figures_of(head_score, bpp, rows, cases, largest):
    """The figures from the lines of an ended search. largest: the largest download of a mix of the material."""
    full = [(r, sum(r["errors"]) / cases) for r in rows if len(r["errors"]) == cases]
    first = next((r for r in rows if r.get("first")), None)
    out = {"match": first is not None, "first": first, "by_tolerance": {}}
    for tol in TOLERANCES:
        hit = next((r for r, s in full if s <= head_score + tol), None)
        out["by_tolerance"][tol] = hit["down"] / bpp if hit else None
    out["figure"] = first["down"] / bpp if first else largest / bpp
    inside = [s for r, s in full if r["down"] <= bpp * EQUAL_BAND]
    out["equal"] = min(inside) if inside else None                   # None: no mix is inside the equal-download band
    return out


def result(material, largest=None):
    """The figures of one material from its file, or None if its search has not ended."""
    rows = whole_lines(out_path(material))
    if not rows or not rows[-1].get("end"):
        return None
    head, rest = rows[0], rows[1:]
    if largest is None:
        import basis_report
        largest = float(basis_report.basis_mixes(basis_report.load()[0], material)[0].max())
    out = figures_of(head["score"], head["bpp"], rest, len(CASES), largest)
    out.update({"target": head["score"], "bpp": head["bpp"], "run": head["source_run"], "level0": head["source_level0"], "clipped": head["clipped"],
                "scored": len(rest), "mixes": head["mixes"], "replaces": head.get("replaces")})
    return out


def extras():
    from ntc import metrics
    for material, (folder, rec, _) in materials().items():
        res, path = result(material), out_path(material).replace(".jsonl", "_extras.json")
        if res is None or os.path.exists(path):
            continue
        ref = reference(material)[0]
        scene, mixes = Scene(ref), Mixes(material)
        ours, _ = decode_v3c(folder, rec, ref)
        sets = {"v3c": ours}
        if res["match"]:
            sets["rival"] = mixes.maps(res["first"]["mix"])
        srgb = lambda m: m[..., 0:3].astype(np.float32) / 255.0  # noqa: E731  the color map as it is stored (sRGB)
        to8 = lambda pictures: np.round(np.stack(pictures) * 255).astype(np.uint8)  # noqa: E731
        out = {"reference": {"clipped": scene.clipped}}
        for key, maps in sets.items():
            inputs, clipped = shading(maps), []
            pictures = [shown(lit(inputs, k), scene.scale)[0] for k in range(len(CASES))]
            out[key] = {"errors": scene.errors(maps, clipped=clipped), "clipped": clipped, "errors_phone": scene.errors(maps, ppd=PPD_PHONE),
                        "psnr_pictures": metrics.psnr(to8(scene.pictures), to8(pictures)),
                        "flip_color_map": flip(srgb(ref), srgb(maps)), "psnr_maps": metrics.psnr(ref, maps)}
        json.dump(out, open(path, "w"), indent=1)
        print("%s: %s" % (material, json.dumps(out)[:300]), flush=True)


# ---- the checks --------------------------------------------------------------------------------------------------------
def anchor():
    import basis_report
    from astc_layouts_report import med
    assert SET == "dev", "check 4 is the figure of P37: run the anchor with SET=dev (`scan` runs checks 2 and 3 for both sets)"
    ratios, worst = [], 0.0
    for material, (folder, rec, _) in materials().items():
        mixes, ref = Mixes(material), reference(material)[0]
        _, level0 = decode_v3c(folder, rec, ref)                                                     # check 2
        want = basis_report.against(basis_report.basis_mixes(basis_report.load()[0], material), rec["bpp"], rec["mips"][0]["psnr_all"])
        rows = []                                                                                    # check 4: the loop of `scan`, squared error as the measure
        search(mixes.order, mixes.down, rec["bpp"] * EQUAL_BAND, lambda i, stop: [10.0 ** (-mixes.psnr[i] / 10.0)],
               10.0 ** (-rec["mips"][0]["psnr_all"] / 10.0), 1, [], rows.append)
        got = figures_of(10.0 ** (-rec["mips"][0]["psnr_all"] / 10.0), rec["bpp"], rows, 1, float(mixes.down.max()))
        assert got["match"] and not want["need"]["bound"], "%s: match %s, bound %s" % (material, got["match"], want["need"]["bound"])
        assert abs(got["figure"] - want["need"]["ratio"]) <= 0.01, "%s: the search gives %.4f, P37 has %.4f" % (material, got["figure"], want["need"]["ratio"])
        equal = -10.0 * math.log10(got["equal"]) if got["equal"] else None
        assert (equal is None) == (want["equal"] is None) and (equal is None or abs(equal - want["equal"]["psnr"]) <= 1e-4), \
            "%s: at equal download the search gives %s dB, P32's rule gives %s" % (material, equal, want["equal"])
        worst = max(worst, check_maps(material, mixes, ref, also=[got["first"]["mix"]]))             # check 3
        ratios.append(got["figure"])
        print("%-18s v3c level 0 %.3f dB (record %s)  search %.4f  P37 %.4f  equal download %s dB  %d of %d mixes read  [%s]" % (
            material, level0, rec["run_id"], got["figure"], want["need"]["ratio"], "%.3f" % equal if equal else "none", len(rows), len(mixes.order),
            mixes.label(got["first"]["mix"])), flush=True)
    assert "%.2f" % med(ratios) == "2.09", "the median is %.4f, P37 has 2.09" % med(ratios)
    print("the anchor passed: check 1 ran in `decodes`; check 2 for %d files; check 3 for %d mixes, largest difference %.6f dB; check 4: median %.4f"
          % (len(ratios), 41 * len(ratios), worst, med(ratios)))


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
    import basis_report
    from astc_layouts_report import mean, med
    todo, basis = materials(), basis_report.load()[0]
    rows = {m: result(m, float(basis_report.basis_mixes(basis, m)[0].max())) for m in todo}
    extra = {m: json.load(open(out_path(m).replace(".jsonl", "_extras.json"))) for m in rows if os.path.exists(out_path(m).replace(".jsonl", "_extras.json"))}
    gaps = ["%s (no end of the search)" % m for m, r in rows.items() if r is None] + ["%s (no secondary scores: run `extras`)" % m for m in rows if m not in extra]
    if gaps:
        raise SystemExit("NOT COMPLETE, nothing is written: " + ", ".join(gaps))
    f = lambda v, form="%.2fx": "no match" if v is None else form % v  # noqa: E731
    out = ["# The v3c file against Basis Universal by FLIP of a rendered picture, %d materials (%s)" % (len(rows), SET), "",
           "Level 0, five lit cases, FLIP (flip-evaluator 1.7, LDR, 67 pixels per degree) against the picture of the uncompressed maps.",
           "The figure = the smallest Basis download whose score is at most the score of the v3c decode / the v3c download.",
           "Equal download = a Basis mix of at most %.2f times the v3c download (the allowance of P32)." % EQUAL_BAND,
           "The rule, the picture and the checks: `experiments/p39_flip.py`. Records: `results/flip/%s/`." % SET, "",
           "| material | v3c: level 0, record | v3c score | figure | with 0.0001 more | with 0.001 more | the rival | its PSNR of the maps | best Basis score at equal download | mixes scored | clipped, most of five cases |",
           "|" + "---|" * 11]
    for m, r in rows.items():
        first = r["first"] or {}
        out.append("| %s | %.2f dB, %s%s | %.5f | %s | %s | %s | %s | %s | %s | %d of %d | %.2f%% |" % (
            name(m), r["level0"], r["run"], "" if not r["replaces"] else " (in place of %s, %.2f dB)" % (r["replaces"]["run"], r["replaces"]["level0"]),
            r["target"], ("%.2fx" % r["figure"]) if r["match"] else "no match (above %.2fx, the largest mix)" % r["figure"],
            f(r["by_tolerance"][0.0001]), f(r["by_tolerance"][0.001]), first.get("label", "-"), "%.2f dB" % first["psnr"] if first else "-",
            "%.5f" % r["equal"] if r["equal"] is not None else "no feasible mix", r["scored"], r["mixes"], 100 * max(r["clipped"])))
    matched = [r for r in rows.values() if r["match"]]
    none = len(rows) - len(matched)
    figures = [r["figure"] for r in rows.values()]
    above = sum(1 for r in rows.values() if r["figure"] > 1 or not r["match"])
    median, need = med(figures), LIMITS["open_count"][SET]
    words = lambda md, ab: "OPEN" if md >= LIMITS["open"] and ab >= need else "CLOSED" if md < LIMITS["small"] else "SMALL"  # noqa: E731
    word = words(median, above)
    limit = " (a lower limit: %d of its materials have no match)" % none if none else ""
    tol = lambda t: [r["by_tolerance"][t] if r["by_tolerance"][t] is not None else r["figure"] for r in rows.values()]  # noqa: E731
    tol_none = lambda t: sum(1 for r in rows.values() if r["by_tolerance"][t] is None)  # noqa: E731
    out += ["", "## The rule", "",
            "Primary outcome: the median figure is **%.2fx**%s, above 1 on %d of %d materials (the line for the count is %d). The word of the rule: **%s**." % (
                median, limit, above, len(rows), need, word),
            "Materials with no match: %d. They have no measured figure; in the median each one is the largest download of a mix / the v3c download." % none]
    if none:
        alone = words(med([r["figure"] for r in matched]), sum(1 for r in matched if r["figure"] > 1)) if matched else "no word"
        out += ["The matched materials alone: median %s, above 1 on %d of %d. With the materials with no match counted as not above 1 and left out of the median, "
                "the word is %s: the word of the rule %s on the lower limits." % (
                    f(med([r["figure"] for r in matched]) if matched else None), sum(1 for r in matched if r["figure"] > 1), len(matched), alone,
                    "DEPENDS" if alone != word else "does not depend")]
    out += ["Mean of the figure: %.2fx%s. Ratio of the summed downloads (the rivals / the v3c files, %d matched materials): %s." % (
                mean(figures), limit, len(matched), f(sum(r["first"]["down"] for r in matched) / sum(r["bpp"] for r in matched) if matched else None)),
            "With 0.0001 more allowed error the median is %.2fx%s, with 0.001 more it is %.2fx%s." % (
                med(tol(0.0001)), " (a lower limit, %d with no match)" % tol_none(0.0001) if tol_none(0.0001) else "",
                med(tol(0.001)), " (a lower limit, %d with no match)" % tol_none(0.001) if tol_none(0.001) else ""),
            "At equal download v3c has the lower error on %d of %d; %d have no feasible Basis mix there." % (
                sum(1 for r in rows.values() if r["equal"] is not None and r["equal"] > r["target"]), len(rows), sum(1 for r in rows.values() if r["equal"] is None)),
            "", "## The v3c file and its rival by other measures (the mixes of the primary search; a search with one of these measures can give another mix)", "",
            "| material | | " + " | ".join("case %d" % (k + 1) for k in range(len(CASES))) + " | clipped, each case | score at 94.82 pixels per degree | PSNR of the five pictures | FLIP of the color map | PSNR of the maps |",
            "|" + "---|" * (len(CASES) + 7)]
    for m, e in extra.items():
        out.append("| %s | uncompressed | %s | %s | | | | |" % (name(m), " | ".join("-" for _ in CASES), " ".join("%.1f%%" % (100 * c) for c in e["reference"]["clipped"])))
        for key in ("v3c", "rival"):
            if key in e:
                v = e[key]
                out.append("| %s | %s | %s | %s | %.5f | %.2f dB | %.5f | %.2f dB |" % (
                    name(m), key, " | ".join("%.5f" % x for x in v["errors"]), " ".join("%.1f%%" % (100 * c) for c in v["clipped"]),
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
