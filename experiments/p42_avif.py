"""P42: AVIF as a rival for the size of the download. The v3c file against AVIF of level 0, at the same PSNR of the maps.

Why: the README says that a v3c file is a smaller download than plain ASTC and than Basis Universal. Both rivals are
block formats that the GPU can sample. For the size of a DOWNLOAD alone there is a stronger kind of rival: an image
codec. AVIF is the still picture format of AV1, each phone of today can decode it, and the device can unpack it one
time and make the mip levels itself. Nothing in this repo has measured it. A note of 15 Dec 2026 (Codex, an
exploratory check with no rule) says that AVIF of level 0 alone needs 18.49 MiB for the eight development materials
where v3sc needs 18.64 MiB. Henry asked for this test on 23 Dec 2026 and gave the ratio, the lines and the setup.
CPU only, on the Mac. No time is a result.

WHAT IS COMPARED. The eight development materials, 2048x2048, seed 0.
  v3c     the files out/p36c_<key>_v3c (records p0012 to p0026). Download = the bytes of its record: 2,449,472 for each
          material (the grids of all 12 mip levels and both decoders, as P37 and P39; the text header of 1.1 kB is not in
          it, 0.05%).
  AVIF    level 0 ONLY. The mip levels are not stored, because the device can make them after it unpacks level 0. So the
          v3c file pays for 12 levels and AVIF pays for one. This choice favors AVIF, and the report says so.
          Download = the sum of the sizes of the .avif files of the material, containers included.
  Quality = the PSNR over the eight channels of level 0 (ntc.metrics.psnr, 8-bit values against the uncompressed maps),
  as every table of the repo.

THE RULE, written on 24 Dec 2026 before any AVIF encode of this experiment.
  Target of a material = the level-0 PSNR of the direct decode of its v3c file (PyTorch, 8 bits).
  The rival = the AVIF mix with the smallest download whose level-0 PSNR is the same or better. Exact: no tolerance. A
    mix is one setting (quality, bit depth) for each stream of the material, each stream with its own.
  ratio = the download of the rival / the download of the v3c file. Above 1: the v3c file is smaller.
  Primary outcome: the median of the ratio over the eight materials (the mean of the 4th and the 5th value), and the
  count of materials with a ratio above 1.
    HOLDS   the median is 1.2 or more, AND the ratio is above 1 on 6 of 8 or more.
    LOST    the median is 1.0 or less.
    TIE     all other cases (also a median of 1.2 or more with fewer than 6 above 1).
  The words are about one claim: "a v3c file is a smaller download than the maps in the best common format, at the same
  PSNR". HOLDS: the claim holds against AVIF too, on these eight. LOST: it does not, and the README must say so next to
  the Basis figure. TIE: no claim against AVIF in either direction.
  The run is one time. No setting is added after the first ratio is known. If a fault is found after that, the fault,
  the old result and the new result are all reported.

THE SETUP OF AVIF. It must be strong: the best that a careful developer gets, not a default.
  Tool: avifenc and avifdec 1.4.2 (the official release, libaom 3.14.1, dav1d 1.5.3), the all-intra mode for stills.
  Streams: color as three planes, 4:4:4. Normal X, normal Y, roughness and AO as one gray image each (4:0:0). Z is
    rebuilt from the decoded X and Y (rebuild_z of P18, as every table of the repo). So each map has its own quality.
  Bit depth: 8 and 10 for every stream; the search picks. The source is 8 bits; 10 bits is the depth inside the codec.
  The conversion to the planes and back is done here in floating point and rounded one time, so that no fast path of a
    library adds an error. The files are standard AVIF files with the right color tags.
  Fixed: one tile, tune for PSNR if the pilot agrees (avifenc tunes a still color image for the eye by default, which
    costs PSNR), one thread for each encode.
  Quality grid: fine. avifenc maps its quality 0..100 to 64 steps of the quantizer. The search gets every one of the
    steps that can be in a best mix: a coarse grid over the whole range first, then every step near the chosen one,
    again and again until the chosen step of each stream has all its neighbors at a distance of 3 or less on both
    sides, at both bit depths.
  THE PILOT fixes the rest: the encoder speed, the color matrix, the tuning, and if one three-plane normal image is
    better than separate X and Y. It runs on three materials that are NOT in the eight, named here before any encode:
    Ground092B (rough), WoodFloor066A (smooth), Carpet011 (a fabric). It scores AVIF against AVIF only: bytes at the same
    PSNR (mean difference of the log of the bytes over the shared range of PSNR). It computes no ratio to a v3c file.
    Speed: the slowest one for which the whole run is estimated at 8 hours or less on this Mac. The other choices: the
    setting with the fewest bytes at the same PSNR; if two are within 0.5% or if the winner depends on the material,
    both go into the search. The result of the pilot is written below in its own commit before the first encode of one
    of the eight materials with these settings.

THE CHECKS, in this order. If one fails, the run stops until the cause is known.
  1  The note is made again with its own setup (Pillow 13.0.0, speed 8, quality 15 25 35 45 55 65 75 85 90 95 100, 8
     bits, the level-0 PSNR of the v3sc records c0524, c0527, c0530 to c0535 as the target): 18.49 MiB for AVIF, 18.64
     MiB for v3sc, and the five quality values of each material. If it does not match, the cause is found and reported.
  2  The level 0 of each v3c decode is within 0.01 dB of its record (as P37 and P39).
  3  The search agrees with a brute-force answer on random made-up data (tests/test_p42_search.py).
  4  The path adds no error of its own: at the lossless setting a gray stream comes back with every value equal.
  5  The chosen mix of each material is decoded again from its files: the PSNR of the eight channels with ntc.metrics is
     the PSNR of the search (within 0.0001 dB), and the file sizes add up to the download of the search. Pillow, an
     independent reader, opens each chosen file and is within 1 step of our decode on every value of a gray stream.
  6  The FLIP score of each v3c decode with the picture of P39 is the score that P39 recorded (within 0.000001).

ALSO REPORTED, whatever they show. None of these changes the word.
  - Each material alone. The mean of the ratio, and the ratio of the summed bytes.
  - v3sc (records c0524, c0527, c0530 to c0535 of P31, seed 0, 2,442,992 bytes for each): the same ratio at the level-0
    PSNR of its record. Six of its eight files are not on this Mac, so it has no FLIP score.
  - The FLIP score of the chosen AVIF mix with the picture of P39 (experiments/p39_flip.py: five lit cases, the
    exposure of the uncompressed maps), next to the score of the v3c file and of the Basis rival of P39. The mix is
    chosen by PSNR. A search by FLIP can give another mix, and it is not done here.
  - The ratio if v3c also stores level 0 only: the first grid of each layer and the near decoder, 2,113,840 bytes. It
    is a sum of the sizes of the parts, not a file that exists, and it needs a check that level 0 reads nothing else.
  - The setting that was chosen for each stream, and how much the strong setup gains over the setup of the note.

WHAT AVIF CANNOT DO, and what this test does not say. A GPU cannot sample an AVIF file. The device must unpack it: to
plain 8-bit textures (at 8 channels about 14 times the size of the v3c file for level 0 alone), or with one more lossy
encode to ASTC. A v3c file can stay as it is in GPU memory and be decoded for each texel. So this test is about the
download only. It says nothing about GPU memory, load time or decode cost, and no result here is a memory result.
Other limits: development materials and one seed, which favor codec A, so HOLDS here would only be a reason for a
held-out test. PSNR is not a perceptual measure. JPEG XL, WebP and a general compressor on top of a v3c file are not
tested.

WHAT I EXPECT (guesses, written before the run, by Claude Opus 5.6). I know the numbers of the note: AVIF at a fast
speed with default tuning is 0.99 times v3sc in the sum, and smaller on four of eight. v3c has 0.1 to 0.9 dB more than
v3sc for the same size, which costs AVIF a few percent more. A slow encoder tuned for PSNR, with 10 bits and a fine
grid, should give AVIF 10% to 25% fewer bytes than the setup of the note.
  - The word: LOST. The median ratio is 0.75 to 0.95. Above 1 on 2 or 3 of 8.
  - Ratio of the summed bytes: 0.80 to 0.95. Against v3sc the median is 0.01 to 0.05 lower than against v3c.
  - The lowest ratio is on Tiles101 or WoodFloor051 (smooth). The highest is on Ground054, Rock035 or Fabric061.
  - 10 bits is chosen for color on 8 of 8, and for most gray streams.
  - With level 0 alone in the v3c file the median ratio is 0.87 to 1.10.
  - FLIP: the chosen AVIF mix has a lower (better) score than the v3c file on 5 or more of 8.

THE RESULT OF THE PILOT, added on 24 Dec 2026 before the first encode of one of the eight materials with this setup
(results/figures/avif_pilot_table.md, results/avif_pilot_runs.jsonl). The outcome, the lines, the checks and the guesses
above did not change. Bytes at the same PSNR, in the order Ground092B, WoodFloor066A, Carpet011.
  Speed    slower is not always smaller here. Against speed 4, speed 0 needs -3.4% to +3.7% and speed 3 needs -3.2% to
           +0.7%; speeds 6 and 8 need up to 28% more. The text above gives one speed, the slowest that fits in 8 hours. That
           would make AVIF weaker on some streams. So each speed that is the best one in a cell of the pilot goes into the
           search: 0, 3 and 4. This favors AVIF.
  Color    YCgCo with 10 bits against BT.709 with 10 bits: -3.5%, -13.4%, +6.4%. The winner depends on the material: both.
           BT.601 and identity win on none. 8 bits needs 4% to 13% more than BT.709 with 10 bits at the mean; it stays in the search.
  Tuning   the default of avifenc for the eye (iq) needs 5% to 15% more bytes for the same PSNR: out. psnr and ssim are
           within 0.2% on four streams and 0.6% on normal Y: both. The chroma delta-q (+0.2%) is within 0.5% of none: both.
  Normal   one three-plane image (identity) against separate X and Y: -2.7%, -6.9%, +29.0%. The winner depends on the
           material: both. So a mix has five streams (X and Y, Z rebuilt) or four (the normal as one image, Z stored). In the
           second layout the normal has one quality for its three planes; each map still has its own.
  Search   the coarse grid runs at speed 3 with tune psnr. Every speed, tuning, matrix and depth is then encoded at every
           quality step within 3 of a chosen step, for the best mix of each layout and for both targets (v3c and v3sc),
           until nothing new is needed. The search is exact over the encodes that exist. It is not a proof over every
           setting of AVIF; a setting that was missed can only make AVIF smaller, so it can only hurt a HOLDS or a TIE.
  Checked  avifenc uses the all-intra mode of libaom for a single image (src/codec_aom.c of libavif 1.4.2). The quality 0..100
           gives 64 different files, as the text above says (quality 100 is lossless).
  A fault of the pilot, found and corrected in the pilot: its first table had points at quality 0, where a smooth map is a
           file of 1 kB, and they ruled the means (55% to 70% on one stream). The table is from a second set of points with no
           file below 32 kB. That limit was set after the first table was seen.

Tool: https://github.com/AOMediaCodec/libavif/releases/tag/v1.4.2, macOS-artifacts.zip, sha256
41f9a3db7b7697aa4f9c83d5e07a1b2e00f28f23676d3f27698eef766689a6b6; avifenc and avifdec go to tools/avif/ (not in git).

Usage, from the repo root (CPU only; the venv of ~/Projects/neural-texture-demo):
  p42_avif.py pilot                the pilot on three materials that are not in the eight; results/avif_pilot_runs.jsonl
  p42_avif.py pilot-report         its tables, AVIF against AVIF only; results/figures/avif_pilot_table.md
  p42_avif.py plan                 the count of the encodes and the hours, from the times of the pilot
  scripts/avif_report.py check     checks 2 and 6, and what level 0 of a v3c file reads
  scripts/avif_report.py note      check 1
  p42_avif.py run MATERIAL ...     the main run; results/avif_runs.jsonl. A run that stopped goes on with the same command
  scripts/avif_report.py report    checks 4 and 5, the table and the word of the rule; results/figures/avif_table.md
Env: WORKERS (default 14), encodes at the same time, each on one thread. P42_CACHE (default runs_cache/p42), for tests.
"""
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p18_astc_layouts import EIGHT, rebuild_z  # noqa: E402

from ntc import avif, metrics  # noqa: E402

RUNS, PILOT_RUNS, PILOT_TABLE = "results/avif_runs.jsonl", "results/avif_pilot_runs.jsonl", "results/figures/avif_pilot_table.md"
CACHE = os.environ.get("P42_CACHE", "runs_cache/p42")  # the environment, so that the worker processes see it too
WORKERS = int(os.environ.get("WORKERS", "14"))
PILOT_MATERIALS = ["acg_ground092b", "acg_woodfloor066a", "acg_carpet011"]
GRAY = ["nx", "ny", "rough", "ao"]
# The result of the pilot, committed before the first encode of one of the eight with it. Each speed, matrix and layout
# that wins on at least one pilot material is in; tune ssim and the chroma delta-q are within 0.5% of the best, which by
# the rule sends both into the search.
#   speeds        avifenc -s of the variants near a chosen step
#   coarse_speed  the speed of the coarse grid (which has tune psnr and no extra option)
#   matrices      CICP matrices of the three-plane streams; a gray stream has none
#   tune, extra   lists for color, normal and gray; an extra is a tuple of -a options, () is none
SETUP = {"speeds": [0, 3, 4], "coarse_speed": 3, "matrices": {"color": [1, 8], "normal": [0]},
         "tune": {"color": ["psnr", "ssim"], "normal": ["psnr", "ssim"], "gray": ["psnr", "ssim"]},
         "extra": {"color": [(), ("enable-chroma-deltaq=1",)], "normal": [()], "gray": [()]}}
DEPTHS = (8, 10)
COARSE_EVERY, NEAR = 4, 3  # the coarse grid is every 4th step and both ends; then every step within 3 of a chosen one
# A mix is color + (nx and ny with Z rebuilt, or the three-plane normal) + rough + ao.
STREAMS = ["color", "nx", "ny", "rough", "ao", "normal"]


def lines(path):
    """The records of a jsonl file. A half line (a run that was killed while it wrote) stops everything: a person looks."""
    if not os.path.exists(path):
        return []
    text = open(path).read()
    out = []
    for k, x in enumerate(text.split("\n")):
        if not x.strip():
            continue
        try:
            out.append(json.loads(x))
        except ValueError:
            raise SystemExit("%s: line %d is not a whole record. Remove that line (its job is then made again) and start again." % (path, k + 1))
    if text and not text.endswith("\n"):
        raise SystemExit("%s: the last line has no line end. Add it, or remove the line, and start again." % path)
    return out


def streams(maps_u8):
    """The images that AVIF can get for one material (H, W, 8). The normal is X and Y as two gray images, or "normal" with all three planes."""
    return {"color": maps_u8[..., 0:3], "nx": maps_u8[..., 3], "ny": maps_u8[..., 4], "rough": maps_u8[..., 6], "ao": maps_u8[..., 7],
            "normal": maps_u8[..., 3:6]}


_images = {}


def images_of(material):
    """Loaded one time per process and material."""
    if material not in _images:
        from ntc.run import get_material
        maps = get_material("textures/%s/material.json" % material, None)
        _images[material] = streams(maps)
    return _images[material]


def setting(quality, depth, matrix, tune, speed, extra=()):
    return {"quality": int(quality), "depth": depth, "matrix": matrix, "tune": tune, "speed": speed, "extra": list(extra)}


def key_of(material, stream, s):
    return (material, stream, s["quality"], s["depth"], s["matrix"], s["tune"], s["speed"], tuple(s["extra"]))


def file_of(material, stream, s):
    more = "".join("_x-" + e for e in s["extra"])  # without this, a job with an -a option would write over the job without it
    return "%s/%s/%s_d%d_q%d_m%s_%s_s%d%s.avif" % (CACHE, material, stream, s["depth"], s["quality"],
                                                  "-" if s["matrix"] is None else s["matrix"], s["tune"], s["speed"], more)


def one_job(job):
    """Encode, decode, score. Runs in a worker process; the parent writes the record."""
    material, stream, s = job
    img, path = images_of(material)[stream], file_of(material, stream, s)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cpu = lambda: sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])  # noqa: E731  user + system of the finished children
    c0 = cpu()
    # A temporary name, then a rename: a killed run never leaves a half file under the name that a record has.
    part = "%s.%d.tmp" % (path, os.getpid())
    size, seconds = avif.encode_timed(img, part, s["quality"], s["depth"], s["speed"], s["matrix"], s["tune"], s["extra"])
    cpu_seconds = cpu() - c0  # avifenc alone: the decoder has not started yet
    error = avif.sse(img, avif.decode(part, s["matrix"]))
    os.replace(part, path)
    return {"material": material, "resolution": img.shape[0], "stream": stream, **s, "bytes": size, "sse": error,
            "seconds": round(seconds, 3), "cpu_seconds": round(cpu_seconds, 3), "file": path}


def done_keys(records):
    """The keys of the jobs whose record and file are there (the file with the size of the record)."""
    return {key_of(r["material"], r["stream"], r) for r in records if os.path.exists(r["file"]) and os.path.getsize(r["file"]) == r["bytes"]}


def slow_first(job):
    """The order of the pool: slow speeds first, then three planes before one, then high quality."""
    _, stream, s = job
    return (s["speed"], stream not in ("color", "normal"), -s["quality"])


def encode_many(jobs, workers=WORKERS, out=RUNS, prefix="av"):
    """One job = (material, stream, setting). One record per finished job, written here only. Returns the new records.

    A job whose record and file are there is not made again. Two calls on the same file at the same time are not safe.
    """
    old = lines(out)
    done = done_keys(old)
    todo = {}
    for m, stream, s in jobs:
        assert out != PILOT_RUNS or m not in EIGHT, "the pilot must not touch %s" % m
        if key_of(m, stream, s) not in done:
            todo[key_of(m, stream, s)] = (m, stream, s)
    if not todo:
        return []
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tool, new, failed, n, t0 = avif.version(), [], [], len(old), time.time()
    print("%d jobs with %d workers" % (len(todo), workers), flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(one_job, job): job for job in sorted(todo.values(), key=slow_first)}
        for f in as_completed(futures):
            if f.exception() is not None:
                failed.append((futures[f], f.exception()))
                print("FAILED %s: %s" % (futures[f], f.exception()), flush=True)
                continue
            n += 1
            rec = {"run_id": "%s%05d" % (prefix, n), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "avif", **f.result(),
                   "workers": workers, "tool": tool}
            with open(out, "a", newline="\n") as h:
                h.write(json.dumps(rec) + "\n")
            new.append(rec)
            print("%s %-18s %-6s d%-2d q%-3d m%-4s %-4s s%d %9d bytes %7.1f s  (%d of %d, %.0f s)" % (
                rec["run_id"], rec["material"], rec["stream"], rec["depth"], rec["quality"], rec["matrix"], rec["tune"], rec["speed"],
                rec["bytes"], rec["seconds"], len(new), len(todo), time.time() - t0), flush=True)
    if failed:
        raise RuntimeError("%d jobs failed, the first: %s: %s" % (len(failed), failed[0][0], failed[0][1]))
    return new


# ---- the pilot --------------------------------------------------------------------------------------------------------
PROBE_Q, PROBE_SPEED, PSNR_RANGE, N_POINTS = [0, 10, 25, 40, 55, 70, 80, 90, 95], 8, (28.0, 50.0), 6
SPEEDS, SPEED_STREAMS, SETUP_SPEED = [0, 1, 2, 3, 4, 6, 8], ["color", "nx", "rough"], 4
PROBE_TUNES = ["psnr", "iq"]  # ssim has the -q mapping of psnr; iq has its own, so it gets its own points
# No point below this size. The first pilot took its lowest point at -q 0, where a smooth map is a file of 400 to 3,000 bytes:
# log(bytes) then jumps by 7 between two points, the line between them means nothing, and one tiny file set the whole mean
# (nx of WoodFloor066A: "speed 0 to 3 need 55% to 70% more than speed 4"). No stream of a useful mix is that small.
MIN_BYTES = 32768


def ref_matrix(stream):
    return 1 if stream in ("color", "normal") else None


def psnr_of(r):
    pixels = r["resolution"] ** 2 * (3 if r["stream"] in ("color", "normal") else 1)
    return metrics.psnr_from_mse(r["sse"] / 255.0 ** 2 / pixels)


def points_of(recs, material, stream, tune="psnr"):
    """The -q values of one stream: N_POINTS with PSNR evenly in the part of PSNR_RANGE that the stream reaches with MIN_BYTES or more."""
    tune = "psnr" if tune == "ssim" else tune
    probe = {r["quality"]: r for r in recs if (r["material"], r["stream"], r["tune"], r["speed"], r["depth"], r["matrix"], r["extra"])
             == (material, stream, tune, PROBE_SPEED, 10, ref_matrix(stream), []) and r["quality"] in [snap(q, tune) for q in PROBE_Q]}
    q = sorted(probe)
    p = np.maximum.accumulate([psnr_of(probe[x]) for x in q])
    size = np.maximum.accumulate([probe[x]["bytes"] for x in q])
    lo = max(PSNR_RANGE[0], np.interp(np.log(MIN_BYTES), np.log(size), p))
    targets = np.linspace(lo, min(PSNR_RANGE[1], p[-1]), N_POINTS)
    return sorted({snap(x, tune) for x in np.interp(targets, p, q)})


def snap(q, tune):
    return min(avif.qualities(tune), key=lambda x: abs(x - q))


def four(points):
    return [points[i] for i in sorted({int(round(k * (len(points) - 1) / 3)) for k in range(4)})]


def pilot():
    materials = sys.argv[2:] or PILOT_MATERIALS
    if set(materials) & set(EIGHT) or not set(materials) <= set(PILOT_MATERIALS):
        raise SystemExit("the pilot runs on %s only, never on one of the eight" % " ".join(PILOT_MATERIALS))
    go = lambda jobs: encode_many(jobs, WORKERS, PILOT_RUNS, "ap")  # noqa: E731
    go([(m, st, setting(snap(q, t), 10, ref_matrix(st), t, PROBE_SPEED)) for m in materials for st in ["color", "normal"] + GRAY
        for t in PROBE_TUNES for q in PROBE_Q])
    recs, jobs = lines(PILOT_RUNS), []
    for m in materials:
        pts = {(st, t): points_of(recs, m, st, t) for st in ["color", "normal"] + GRAY for t in ["psnr", "ssim", "iq"]}
        for st in SPEED_STREAMS:                                                    # part 1: speed
            jobs += [(m, st, setting(q, 10, ref_matrix(st), "psnr", s)) for s in SPEEDS for q in four(pts[st, "psnr"])]
        at = lambda st, q, depth=10, matrix=1, tune="psnr", extra=(): (  # noqa: E731
            m, st, setting(q, depth, matrix if st in ("color", "normal") else None, tune, SETUP_SPEED, extra))
        for q in pts["color", "psnr"]:                                             # part 2: setup
            jobs += [at("color", q, depth, matrix) for matrix in (0, 1, 6, 8) for depth in DEPTHS]
            jobs.append(at("color", q, extra=("enable-chroma-deltaq=1",)))
        for t in ["ssim", "iq"]:
            jobs += [at("color", q, tune=t) for q in pts["color", t]]
        for st in GRAY:
            jobs += [at(st, q, tune=t) for t in ["psnr", "ssim", "iq"] for q in pts[st, t]]
            jobs += [at(st, q, depth=8) for q in pts[st, "psnr"]]
        jobs += [at("normal", q, matrix=matrix) for matrix in (0, 1) for q in pts["normal", "psnr"]]
    go(jobs)


# ---- the tables of the pilot ------------------------------------------------------------------------------------------
def frontier(points):
    """(PSNR, bytes) pairs to the curve log(bytes) over PSNR: a point that costs more and is not better is dropped."""
    best, p, b = -np.inf, [], []
    for q, size in sorted(points, key=lambda x: (x[1], -x[0])):
        if q > best:
            best = q
            p.append(q)
            b.append(np.log(size))
    return np.array(p), np.array(b)


def bytes_diff(test, ref):
    """(percent more bytes of `test` than `ref` at the same PSNR, width of the shared PSNR range in dB)."""
    (tp, tb), (rp, rb) = frontier(test), frontier(ref)
    lo, hi = max(tp[0], rp[0]), min(tp[-1], rp[-1])
    if hi <= lo:
        return None, 0.0
    x = np.linspace(lo, hi, 2001)
    return 100.0 * (np.exp(np.mean(np.interp(x, tp, tb) - np.interp(x, rp, rb))) - 1), hi - lo


def table(title, rows, materials):
    out = ["", "### " + title, "", "| setting | " + " | ".join(materials) + " | mean |", "|---|" + "---|" * (len(materials) + 1)]
    for name, cells in rows:
        have = [d for d, _ in cells if d is not None]
        out.append("| %s | " % name + " | ".join("no shared range" if d is None else "%+.1f%% (%.0f dB)" % (d, w) for d, w in cells)
                   + " | %s |" % ("%+.1f%%" % np.mean(have) if len(have) == len(cells) else "-"))
    return out


def pilot_report():
    recs, mats = lines(PILOT_RUNS), PILOT_MATERIALS
    assert recs and not {r["material"] for r in recs} & set(EIGHT)
    index = {key_of(r["material"], r["stream"], r): r for r in recs}

    def get(m, st, q, depth=10, matrix=1, tune="psnr", speed=SETUP_SPEED, extra=()):
        return index[key_of(m, st, setting(q, depth, matrix if st in ("color", "normal") else None, tune, speed, extra))]

    def curve(m, st, tune="psnr", qs=None, **kw):
        return [(psnr_of(r), r["bytes"]) for r in (get(m, st, q, tune=tune, **kw) for q in (qs or points_of(recs, m, st, tune)))]

    out = ["# The pilot of P42: the setup of AVIF, AVIF against AVIF only", "",
           "Three materials that are not in the eight: %s. Level 0, 2048x2048. Each cell: the bytes of the setting against the reference "
           "at the same PSNR (mean difference of log bytes over the shared PSNR range, linear interpolation of log bytes over PSNR); "
           "in brackets the width of that range. Negative = fewer bytes than the reference. Written by `experiments/p42_avif.py "
           "pilot-report` from `results/avif_pilot_runs.jsonl` (%d records). No point is below %d bytes."
           % (", ".join(mats), len(recs), MIN_BYTES), "",
           "## Part 1: encoder speed (10 bit, color matrix 1, tune psnr, 4 quality points; reference: speed %d)" % SETUP_SPEED]
    speed_q = lambda m, st: four(points_of(recs, m, st))  # noqa: E731
    for st in SPEED_STREAMS:
        out += table("stream %s" % st, [("speed %d" % s, [bytes_diff(curve(m, st, qs=speed_q(m, st), speed=s),
                     curve(m, st, qs=speed_q(m, st))) for m in mats]) for s in SPEEDS], mats)
    out += ["", "### Encode time of one stream of 2048x2048, mean over 3 materials x 4 qualities, one thread for each encode, "
            "%s workers on %d logical CPUs (wall seconds / CPU seconds)" % (sorted({r["workers"] for r in recs}), os.cpu_count()), "",
            "| speed | " + " | ".join(SPEED_STREAMS) + " |", "|---|" + "---|" * len(SPEED_STREAMS)]
    for s in SPEEDS:
        cells = []
        for st in SPEED_STREAMS:
            rs = [get(m, st, q, speed=s) for m in mats for q in speed_q(m, st)]
            cells.append("%.1f / %.1f (max %.0f)" % (np.mean([r["seconds"] for r in rs]), np.mean([r["cpu_seconds"] for r in rs]),
                                                     max(r["seconds"] for r in rs)))
        out.append("| %d | %s |" % (s, " | ".join(cells)))
    out += ["", "## Part 2: setup (speed %d)" % SETUP_SPEED]
    names = {0: "identity", 1: "BT.709", 6: "BT.601", 8: "YCgCo"}
    out += table("color: matrix and depth, tune psnr (reference: BT.709, 10 bit)",
                 [("%s, %d bit" % (names[x], d), [bytes_diff(curve(m, "color", matrix=x, depth=d), curve(m, "color")) for m in mats])
                  for x in (0, 1, 6, 8) for d in DEPTHS], mats)
    for st in ["color"] + GRAY:
        out += table("%s: tune, 10 bit (reference: psnr)" % st,
                     [(t, [bytes_diff(curve(m, st, tune=t), curve(m, st)) for m in mats]) for t in ["ssim", "iq"]], mats)
    out += table("gray streams: 8 bit (reference: 10 bit), tune psnr",
                 [(st, [bytes_diff(curve(m, st, depth=8), curve(m, st)) for m in mats]) for st in GRAY], mats)
    out += table("color: enable-chroma-deltaq=1 (reference: 0), BT.709, 10 bit, tune psnr",
                 [("deltaq 1", [bytes_diff(curve(m, "color", extra=("enable-chroma-deltaq=1",)), curve(m, "color")) for m in mats])], mats)

    # Normal: one three-plane image against X and Y with Z rebuilt. PSNR is over the three channels against the source map.
    rows, separate = {0: [], 1: []}, []
    for m in mats:
        ref = images_of(m)["normal"]
        planes = {st: [get(m, st, q) for q in points_of(recs, m, st)] for st in ("nx", "ny")}
        dec = {st: [avif.decode(r["file"]) for r in rs] for st, rs in planes.items()}
        pairs = [(metrics.psnr(ref, np.stack([x, y, rebuild_z(x, y)], -1)), a["bytes"] + b["bytes"])
                 for a, x in zip(planes["nx"], dec["nx"]) for b, y in zip(planes["ny"], dec["ny"])]
        separate.append(pairs)
        for matrix in (0, 1):
            rows[matrix].append(bytes_diff(curve(m, "normal", matrix=matrix), pairs))
    out += table("normal: one three-plane image, 10 bit, tune psnr (reference: separate X and Y, Z rebuilt, the best pair for each rate)",
                 [("three planes, %s" % names[x], rows[x]) for x in (0, 1)], mats)
    os.makedirs(os.path.dirname(PILOT_TABLE), exist_ok=True)
    open(PILOT_TABLE, "w", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))


# ---- the main run -----------------------------------------------------------------------------------------------------
def kind_of(stream):
    return stream if stream in ("color", "normal") else "gray"


def matrices_of(stream):
    return SETUP["matrices"].get(kind_of(stream), [None])


def variants(stream):
    """Every (depth, matrix, tune, speed, extra) that the search gets near a chosen step of this stream."""
    kind = kind_of(stream)
    return [(d, x, t, v, tuple(e)) for d in DEPTHS for x in matrices_of(stream) for t in SETUP["tune"][kind]
            for v in SETUP["speeds"] for e in SETUP["extra"][kind]]


def job_of(material, stream, q, variant):
    depth, matrix, tune, speed, extra = variant
    return (material, stream, setting(q, depth, matrix, tune, speed, extra))


def grid(tune, extra):
    """The steps that can be encoded: -q 100 is lossless, and libaom refuses the chroma delta-q there."""
    return [q for q in avif.qualities(tune) if q < 100 or not any("deltaq" in e for e in extra)]


def coarse_jobs(material):
    """Every 4th step and both ends, for each stream, matrix and depth, at the coarse speed, tune psnr, no extra option."""
    g = grid("psnr", ())
    qs = sorted(set(g[::COARSE_EVERY] + [g[0], g[-1]]))
    return [job_of(material, stream, q, (d, x, "psnr", SETUP["coarse_speed"], ())) for stream in STREAMS
            for d in DEPTHS for x in matrices_of(stream) for q in qs]


def jobs_near(material, results):
    """Every job that the rule needs near the chosen steps of `results` (= avif_report.solve(material)): for each target,
    both layouts, each stream of the mix, every variant, the steps within NEAR of the chosen one. No file is read."""
    jobs = {}
    for result in results:
        for mix in result["layouts"].values():
            if not mix or not mix["choice"]:
                continue
            for stream, rec in mix["choice"].items():
                for v in variants(stream):
                    tune, extra = v[2], v[4]
                    steps = avif.qualities(tune)  # positions in the whole list; a variant can then drop -q 100
                    i = min(range(len(steps)), key=lambda k: abs(steps[k] - rec["quality"]))
                    for q in steps[max(0, i - NEAR):i + NEAR + 1]:
                        if q in grid(tune, extra):
                            job = job_of(material, stream, q, v)
                            jobs[key_of(*job)] = job
    return list(jobs.values())


def reached(result):
    return any(mix and mix["choice"] for mix in result["layouts"].values())


def run(materials=None, runs=RUNS, targets=None):
    """The coarse grid of all materials, then rounds: solve each material, encode what is missing near its chosen steps,
    until nothing is missing. All materials share one pool in each round.
    For a test only: `runs` is another records file, `targets` goes to solve() for a material with no v3c file."""
    materials = materials or sys.argv[2:]
    if not materials:
        raise SystemExit("usage: p42_avif.py run MATERIAL ...   (the eight: %s)" % " ".join(EIGHT))
    import avif_report
    encode_many([j for m in materials for j in coarse_jobs(m)], out=runs)
    pending, round_ = list(materials), 0
    while pending:
        round_ += 1
        jobs = {}
        for material in pending:
            results = avif_report.solve(material, targets)
            for result in results:
                if not reached(result):
                    raise SystemExit("%s: no layout reaches the target %s after the coarse grid; nothing near it can be chosen"
                                     % (material, result["target"]))
            done = done_keys([r for r in lines(runs) if r["material"] == material])
            need = [j for j in jobs_near(material, results) if key_of(*j) not in done]
            print("round %d, %s: %s" % (round_, material, "%d jobs missing" % len(need) if need else "nothing new is needed"), flush=True)
            if need:
                jobs[material] = need
        encode_many([j for need in jobs.values() for j in need], out=runs)
        pending = list(jobs)  # a material with nothing missing has no new record, so its choice cannot change


# ---- the plan ---------------------------------------------------------------------------------------------------------
TIMED_AS = {"color": "color", "normal": "color", "nx": "nx", "ny": "nx", "rough": "rough", "ao": "rough"}
# How many different steps of one stream the refinement gets, over two targets, two layouts and all rounds. A guess:
# 7 is one window (all chosen steps equal and no move), 11 and 17 allow for different choices and moves.
SPANS = (7, 11, 17)


def plan():
    """Counts and hours for the eight. Reads the pilot records only, no map."""
    recs = lines(PILOT_RUNS)
    wall = {}
    for s in sorted(set(SETUP["speeds"] + [SETUP["coarse_speed"]])):
        for st in SPEED_STREAMS:
            have = [r["seconds"] for m in PILOT_MATERIALS for q in four(points_of(recs, m, st)) for r in recs
                    if (r["material"], r["stream"], r["quality"], r["depth"], r["matrix"], r["tune"], r["speed"], r["extra"])
                    == (m, st, q, 10, ref_matrix(st), "psnr", s, []) and r["workers"] == 14]
            assert have, "the pilot has no time for speed %d, stream %s" % (s, st)
            wall[s, st] = float(np.mean(have))
    seconds = lambda stream, speed: wall[speed, TIMED_AS[stream]]  # noqa: E731
    print("wall seconds of one stream of the pilot (14 workers), used for: color and normal = color, ny = nx, ao = rough")
    for s, st in wall:
        print("  speed %d  %-6s %6.1f s" % (s, st, wall[s, st]))
    coarse = [j for m in EIGHT for j in coarse_jobs(m)]
    coarse_s = sum(seconds(st, s["speed"]) for _, st, s in coarse)
    print("coarse grid: %d jobs (%d per material), %.2f h with %d workers" % (len(coarse), len(coarse) // len(EIGHT), coarse_s / WORKERS / 3600, WORKERS))
    coarse_keys = {key_of(*j)[1:] for j in coarse_jobs(EIGHT[0])}
    for span in SPANS:
        n, total = 0.0, 0.0
        for stream in STREAMS:
            for v in variants(stream):
                # the part of the window that the coarse grid has already made: about one step in COARSE_EVERY
                made = span / COARSE_EVERY if key_of(*job_of("x", stream, 0, v))[1:] in coarse_keys else 0
                n += span - made
                total += (span - made) * seconds(stream, v[3])
        n, total = n * len(EIGHT), total * len(EIGHT)
        print("refinement, %2d steps of each stream: about %5d jobs, %5.1f h; with the coarse grid %5d jobs, %5.1f h" % (
            span, round(n), total / WORKERS / 3600, round(n) + len(coarse), (total + coarse_s) / WORKERS / 3600))
    print("not in the hours: decode and score of each file, loading of the maps, and solve() between the rounds")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"pilot": pilot, "pilot-report": pilot_report, "plan": plan, "run": run}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
