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

CHANGED AFTER THE ONE REVIEW of the rule and the code (Codex, gpt-6.3-astra, read-only: REJECT, ten problems), on 24 Dec
2026, before the first encode of one of the eight materials with this setup. The ratio, the lines, the materials, "level 0
only" and the guesses did not change. Where this part is different from the text above, this part is the rule.
  Search   the coarse grid could stop at a mix that is not the smallest (Codex built a case that is 4.8% too large). Now
           the first round is every one of the 64 quality steps for every stream, matrix and depth, at speed 3 with tune
           psnr: over these the search is exact. Then the other speeds and options are encoded at every step within 3 of a
           chosen step, one at a time from that base, as the pilot compared them: speed 0, speed 4, tune ssim, and the
           chroma delta-q for color. Combinations of them are not tried. In no cell of the pilot does ssim or the delta-q
           save as much as 0.1% against the base.
  Color    identity with 10 bits is 0.486% from the best on Carpet011, so the 0.5% rule sends it into the search too (the
           table showed 0.5%). Color matrices: identity, BT.709, YCgCo.
  Restart  the job list of each round is written to results/avif_rounds.jsonl before the round starts, and a round is
           finished before the next choice. So a stop cannot change the answer.
  Report   it stops if a required encode is missing, if there is one that is not required, or if a file, its sha256 or the
           tool version is wrong. The errors are compared as exact integers.
  Bytes    the v3c download is now every file of its folder, with the header that the reader needs: 2,450,600 to 2,450,615
           bytes. This is against v3c by 0.05%. v3sc keeps the bytes of its records, because six of its folders are not on
           this Mac. Level 0 alone: 2,113,840 bytes and the header.
  Hours    the line of 8 hours chose the speeds and is not a limit for the run. The run ends when nothing new is needed. A
           search that did not end gives no word.
  Pilot    the limit of 32 kB is now applied to each file and not to an estimate; the table is made again from the same
           records. Corrected cells, for the numbers above: the three-plane
           normal on Ground092B is +1.3% and not -2.7%, so X and Y win there, and both layouts stay in. Speeds 6 and 8 need
           up to 25% more. The tuning for the eye needs 5% to 15% more at the mean; ssim +0.23% at most on four streams and
           +0.42% on normal Y. The best speeds of the cells are still 0, 3 and 4.
  Kept     the conversion to the planes rounds a tie to the even value, and H.273 rounds it away from zero. An encoder is
           free to choose, both are at the same distance, and on the pilot materials the planes alone differ by 0.1 dB or
           less at 53 dB (8 bits) and by nothing at 10 bits.
  Limit    our decode of 10-bit BT.709 color is more exact than that of a stock decoder (Pillow: up to 3 steps off). A
           developer who uses the stock path gets less from AVIF. This favors AVIF, and the report gives the size of it.

THE RESULT, added on 24 Dec 2026 after the one run (12,272 encodes, 3 rounds, 00:56 to 06:08) and the one report
(results/figures/avif_table.md, results/avif_report.json). No setting was added after the first ratio. All six checks passed.
  The word: LOST. Median ratio 0.774, mean 0.771, 0.386 to 1.134, above 1 on 3 of 8 (Rock035 1.087, Ground054 1.023,
    Fabric061 1.134). Summed: AVIF 14.41 MiB, v3c 18.70 MiB, ratio 0.771.
  v3sc     median 0.755, above 1 on the same 3, summed 13.87 against 18.64 MiB. The strong setup needs 25% fewer bytes than
           the setup of the note in the sum (15% to 50% for one material).
  Level 0 alone in the v3c file: median 0.897, above 1 on 4 of 8. So the mip levels are about half of the gap and not all of it.
  FLIP     the AVIF mix has the lower score on 4 of 8 (Tiles101, Rock035, Ground054, Bark012); the median of AVIF / v3c is
           1.005. AVIF is smaller AND better on Tiles101 and Bark012, v3c is smaller AND better on Fabric061, the other five are
           split. The mix was chosen by PSNR. Nobody has measured the ratio of the bytes at the same FLIP.
  The limit about a stock decoder does not touch this result: every chosen color stream is YCgCo, and Pillow reads the
           chosen files of all eight with the same PSNR as our decode. The decoder of a phone was not tried.
  Guesses that were right: the word, the median, the count above 1, the step from v3c to v3sc (0.019), the lowest (WoodFloor051)
           and the highest (Fabric061), 10 bits for color on 8 of 8 and for 28 of 32 gray streams, level 0 alone.
  Guesses that were wrong: the summed ratio (0.80 to 0.95; it is 0.771), which was too kind to v3c, and FLIP (5 or more of
           8; it is 4), which was too kind to AVIF. The 10% to 25% of the strong setup is too low for Tiles101, WoodFloor051 and Bricks059.

Tool: https://github.com/AOMediaCodec/libavif/releases/tag/v1.4.2, macOS-artifacts.zip, sha256
41f9a3db7b7697aa4f9c83d5e07a1b2e00f28f23676d3f27698eef766689a6b6; avifenc and avifdec go to tools/avif/ (not in git).

Usage, from the repo root (CPU only; the venv of ~/Projects/neural-texture-demo):
  p42_avif.py pilot                the pilot on three materials that are not in the eight; results/avif_pilot_runs.jsonl
  p42_avif.py pilot-report         its tables, AVIF against AVIF only; results/figures/avif_pilot_table.md
  p42_avif.py plan                 the count of the encodes and the hours, from the times of the pilot
  scripts/avif_report.py check     checks 2 and 6, and what level 0 of a v3c file reads
  scripts/avif_report.py note      check 1
  p42_avif.py run                  the main run on the eight; results/avif_runs.jsonl and results/avif_rounds.jsonl. A run that
                                   stopped goes on with the same command
  scripts/avif_report.py report    checks 4 and 5, the table and the word of the rule; results/figures/avif_table.md
  scripts/avif_report.py replay    the word again from the records alone
Env: WORKERS (default 14), encodes at the same time, each on one thread. P42_CACHE (default runs_cache/p42), for tests.
"""
import fcntl
import hashlib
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
ROUNDS = "results/avif_rounds.jsonl"  # one line for each round, written before its first encode
NOTE_CHECK, CHECKS = "results/avif_note_check.json", "results/avif_checks.json"  # check 1, and checks 2 and 6 (avif_report.py)
CACHE = os.environ.get("P42_CACHE", "runs_cache/p42")  # the environment, so that the worker processes see it too
POOL = ProcessPoolExecutor  # a test uses threads, to put a fake encoder or a small image in place
WORKERS = int(os.environ.get("WORKERS", "14"))
PILOT_MATERIALS = ["acg_ground092b", "acg_woodfloor066a", "acg_carpet011"]
GRAY = ["nx", "ny", "rough", "ao"]
# The result of the pilot, committed before the first encode of one of the eight with it.
#   matrices          CICP matrices of the three-plane streams; a gray stream has none
#   base              the setting of the full grid: every step of the quality, for every stream, matrix and depth
#   one_change        near a chosen step, the base with ONE thing changed, one at a time, as the pilot compared them.
#   one_change_color  No two changes at the same time (there is no "speed 0 with ssim"). The second list is for color only.
SETUP = {"matrices": {"color": [0, 1, 8], "normal": [0]},
         "base": {"speed": 3, "tune": "psnr", "extra": ()},
         "one_change": [{"speed": 0}, {"speed": 4}, {"tune": "ssim"}],
         "one_change_color": [{"extra": ("enable-chroma-deltaq=1",)}]}
DEPTHS = (8, 10)
NEAR = 3  # after the full grid: every step within 3 of a chosen one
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
            "seconds": round(seconds, 3), "cpu_seconds": round(cpu_seconds, 3), "file": path, "sha256": sha256_of(path)}


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def done_keys(records):
    """The keys of the jobs whose record and file are there (the file with the size of the record)."""
    return {key_of(r["material"], r["stream"], r) for r in records if os.path.exists(r["file"]) and os.path.getsize(r["file"]) == r["bytes"]}


def slow_first(job):
    """The order of the pool: slow speeds first, then three planes before one, then high quality."""
    _, stream, s = job
    return (s["speed"], stream not in ("color", "normal"), -s["quality"])


def encode_many(jobs, workers=None, out=RUNS, prefix="av"):
    """One job = (material, stream, setting). One record per finished job, written here only. Returns the new records.

    A job whose record and file are there is not made again. Two calls on the same file at the same time are not safe.
    """
    workers = workers or WORKERS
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
    with POOL(workers) as pool:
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
    if len(tp) < 2 or len(rp) < 2:  # one point is not a curve
        return None, 0.0
    lo, hi = max(tp[0], rp[0]), min(tp[-1], rp[-1])
    if hi <= lo:
        return None, 0.0
    x = np.linspace(lo, hi, 2001)
    return 100.0 * (np.exp(np.mean(np.interp(x, tp, tb) - np.interp(x, rp, rb))) - 1), hi - lo


def percent(d):
    """Two decimals below 1%: 0.4858% was shown as 0.5%, and a rule used it."""
    return ("%+.2f%%" if abs(d) < 1 else "%+.1f%%") % d


def big_enough(records):
    """MIN_BYTES on the records themselves: the points were chosen at speed 8, and other settings give other sizes."""
    return [r for r in records if r["bytes"] >= MIN_BYTES]


def table(title, rows, materials):
    out = ["", "### " + title, "", "| setting | " + " | ".join(materials) + " | mean |", "|---|" + "---|" * (len(materials) + 1)]
    for name, cells in rows:
        have = [d for d, _ in cells if d is not None]
        out.append("| %s | " % name + " | ".join("no shared range" if d is None else "%s (%.0f dB)" % (percent(d), w) for d, w in cells)
                   + " | %s |" % (percent(np.mean(have)) if len(have) == len(cells) else "-"))
    return out


def pilot_report():
    recs, mats = lines(PILOT_RUNS), PILOT_MATERIALS
    assert recs and not {r["material"] for r in recs} & set(EIGHT)
    index = {key_of(r["material"], r["stream"], r): r for r in recs}

    def get(m, st, q, depth=10, matrix=1, tune="psnr", speed=SETUP_SPEED, extra=()):
        return index[key_of(m, st, setting(q, depth, matrix if st in ("color", "normal") else None, tune, speed, extra))]

    def curve(m, st, tune="psnr", qs=None, **kw):
        return [(psnr_of(r), r["bytes"]) for r in big_enough(get(m, st, q, tune=tune, **kw) for q in (qs or points_of(recs, m, st, tune)))]

    out = ["# The pilot of P42: the setup of AVIF, AVIF against AVIF only", "",
           "Three materials that are not in the eight: %s. Level 0, 2048x2048. Each cell: the bytes of the setting against the reference "
           "at the same PSNR (mean difference of log bytes over the shared PSNR range, linear interpolation of log bytes over PSNR); "
           "in brackets the width of that range. Negative = fewer bytes than the reference. Written by `experiments/p42_avif.py "
           "pilot-report` from `results/avif_pilot_runs.jsonl` (%d records). No file of a curve is below %d bytes; a curve has 2 points or more."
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
        planes = {st: big_enough(get(m, st, q) for q in points_of(recs, m, st)) for st in ("nx", "ny")}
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


def settings_of(stream):
    """The base and the base with one change: (speed, tune, extra)."""
    changes = [{}] + SETUP["one_change"] + (SETUP["one_change_color"] if stream == "color" else [])
    return [(c["speed"], c["tune"], tuple(c["extra"])) for c in ({**SETUP["base"], **one} for one in changes)]


def variants(stream):
    """Every (depth, matrix, tune, speed, extra) that the search gets near a chosen step of this stream. The first of each
    depth and matrix is the base."""
    return [(d, x, tune, speed, extra) for d in DEPTHS for x in matrices_of(stream) for speed, tune, extra in settings_of(stream)]


def grid(tune, extra):
    """The steps that can be encoded: -q 100 is lossless, and libaom refuses the chroma delta-q there."""
    return [q for q in avif.qualities(tune) if q < 100 or not any("deltaq" in e for e in extra)]


def jobs_at(material, stream, q):
    """The jobs of one step of one stream: every variant that can have it."""
    return [(material, stream, setting(q, d, x, tune, speed, extra)) for d, x, tune, speed, extra in variants(stream) if q in grid(tune, extra)]


def full_jobs(material):
    """The full grid: every step, stream, matrix and depth, at the base setting."""
    base = SETUP["base"]
    return [(material, stream, setting(q, d, x, base["tune"], base["speed"], base["extra"])) for stream in STREAMS
            for d in DEPTHS for x in matrices_of(stream) for q in grid(base["tune"], base["extra"])]


def steps_near(results):
    """{stream: [qualities]} of one material: every step within NEAR of a chosen one of `results` (= avif_report.solve),
    over the targets and both layouts. tune ssim has the steps of psnr. No file is read."""
    steps, near = avif.qualities(SETUP["base"]["tune"]), {}
    for result in results:
        for mix in result["layouts"].values():
            if not mix or not mix["choice"]:
                continue
            for stream, rec in mix["choice"].items():
                i = min(range(len(steps)), key=lambda k: abs(steps[k] - rec["quality"]))
                near.setdefault(stream, set()).update(steps[max(0, i - NEAR):i + NEAR + 1])
    return {stream: sorted(near[stream]) for stream in STREAMS if stream in near}


def read_rounds(path=ROUNDS):
    """The lines of the rounds file: line 0 is the full grid, then the steps of each round, then {"end": true}."""
    rounds = lines(path)
    for n, line in enumerate(rounds):
        kind = "full_grid" if n == 0 else "end" if "end" in line else "steps"
        if line.get("round") != n or kind not in line or ("end" in line and n != len(rounds) - 1):
            raise SystemExit("%s: line %d is not the line of round %d of a run" % (path, n + 1, n))
    return rounds


def required_jobs(rounds):
    """{key: job} of all the rounds: what the run must have encoded, and nothing else."""
    jobs = {}
    for line in rounds:
        new = [j for m in line["materials"] for j in full_jobs(m)] if line.get("full_grid") else [
            j for m, of in line.get("steps", {}).items() for stream, qs in of.items() for q in qs for j in jobs_at(m, stream, q)]
        jobs.update((key_of(*j), j) for j in new)
    return jobs


def add_round(path, rounds, line):
    """Written and on the disk before the first encode of the round."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="\n") as f:
        f.write(json.dumps(line) + "\n")
        f.flush()
        os.fsync(f.fileno())
    rounds.append(line)


def check_records(records, rounds, path):
    """Stops on a record that the rounds do not ask for, two different records of one job, or another tool."""
    need, tool, seen = required_jobs(rounds), avif.version(), {}
    for r in records:
        key, got = key_of(r["material"], r["stream"], r), (r["bytes"], r["sse"], r.get("sha256"))
        if key not in need:
            raise SystemExit("%s: %s is a job that no round asks for: %s" % (path, r["run_id"], key))
        if r["tool"] != tool:
            raise SystemExit("%s: %s is from another tool: %s (this is %s)" % (path, r["run_id"], r["tool"], tool))
        if seen.setdefault(key, got) != got:
            raise SystemExit("%s: %s: an other record of the same job has other bytes, error or file: %s" % (path, r["run_id"], key))


def check_gate():
    """The checks that come before the run."""
    for path, field, stage in ((NOTE_CHECK, "match", "note"), (CHECKS, "passed", "check")):
        if not os.path.exists(path) or json.load(open(path)).get(field) is not True:
            raise SystemExit('%s does not say "%s": true. Run scripts/avif_report.py %s first.' % (path, field, stage))


def reached(result):
    return any(mix and mix["choice"] for mix in result["layouts"].values())


def run(materials=None, runs=RUNS, targets=None, rounds=ROUNDS, checks=True):
    """The full grid of all materials, then rounds. The steps of a round are fixed in the rounds file before its first
    encode. A restart reads the file, makes every job of every round in it, and only then calls solve(): so a run that was
    stopped gives the same rounds, jobs and choice as a run that was not. All materials share one pool in each round.
    The arguments are for a test only (the main run has none): other materials, files, targets for solve(), no checks."""
    materials = list(materials or EIGHT)
    if checks:
        check_gate()
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, "run.lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("another run is at work (%s)" % lock.name)
        history, records = read_rounds(rounds), lines(runs)
        if not history:
            if records:
                raise SystemExit("%s has records and %s has no round: they are not of one run" % (runs, rounds))
            add_round(rounds, history, {"round": 0, "full_grid": True, "materials": materials})
        if history[0]["materials"] != materials:
            raise SystemExit("%s is a run of other materials: %s" % (rounds, " ".join(history[0]["materials"])))
        check_records(records, history, runs)
        import avif_report
        while True:
            have = required_jobs(history)
            encode_many(list(have.values()), out=runs)
            if "end" in history[-1]:
                print("the search is complete: %d rounds, %d jobs" % (len(history) - 1, len(have)), flush=True)
                return
            pending = history[-1].get("steps", materials)  # no new record of a material: its choice cannot change
            new = {}
            for material in [m for m in materials if m in pending]:
                results = avif_report.solve(material, targets)
                for result in results:
                    if not reached(result):
                        raise SystemExit("%s: no layout reaches the target %s after the full grid; nothing near it can be chosen"
                                         % (material, result["target"]))
                of = {stream: [q for q in qs if any(key_of(*j) not in have for j in jobs_at(material, stream, q))]
                      for stream, qs in steps_near(results).items()}
                of = {stream: qs for stream, qs in of.items() if qs}
                if of:
                    new[material] = of
                print("round %d, %s: %s" % (len(history), material, "new steps %s" % of if of else "nothing new is needed"), flush=True)
            add_round(rounds, history, {"round": len(history), "steps": new} if new else {"round": len(history), "end": True})


# ---- the plan ---------------------------------------------------------------------------------------------------------
TIMED_AS = {"color": "color", "normal": "color", "nx": "nx", "ny": "nx", "rough": "rough", "ao": "rough"}
# How many different steps of one stream the refinement gets, over two targets, two layouts and all rounds. A guess:
# 7 is one window (all chosen steps equal and no move), 11 and 17 allow for different choices and moves.
SPANS = (7, 11, 17)


def plan():
    """Counts and hours for the eight. Reads the pilot records only, no map."""
    recs = lines(PILOT_RUNS)
    wall = {}
    for s in sorted({speed for st in STREAMS for speed, _, _ in settings_of(st)}):
        for st in SPEED_STREAMS:
            have = [r["seconds"] for m in PILOT_MATERIALS for q in four(points_of(recs, m, st)) for r in recs
                    if (r["material"], r["stream"], r["quality"], r["depth"], r["matrix"], r["tune"], r["speed"], r["extra"])
                    == (m, st, q, 10, ref_matrix(st), "psnr", s, []) and r["workers"] == 14]
            assert have, "the pilot has no time for speed %d, stream %s" % (s, st)
            wall[s, st] = float(np.mean(have))
    seconds = lambda jobs: sum(wall[s["speed"], TIMED_AS[st]] for _, st, s in jobs)  # noqa: E731
    print("wall seconds of one stream of the pilot (14 workers), used for: color and normal = color, ny = nx, ao = rough")
    for s, st in wall:
        print("  speed %d  %-6s %6.1f s" % (s, st, wall[s, st]))
    full = [j for m in EIGHT for j in full_jobs(m)]
    in_full = {key_of(*j) for j in full}
    workers = (14, 16)
    hours = lambda t: ", ".join("%.1f h with %d workers" % (t / w / 3600, w) for w in workers)  # noqa: E731
    print("full grid: %d jobs (%d per material), %s" % (len(full), len(full) // len(EIGHT), hours(seconds(full))))
    for span in SPANS:
        # a window of `span` steps from the middle of the grid, for each stream; the base jobs in it are in the full grid
        steps = avif.qualities("psnr")
        window = steps[len(steps) // 2 - span // 2:][:span]
        near = [j for m in EIGHT for st in STREAMS for q in window for j in jobs_at(m, st, q) if key_of(*j) not in in_full]
        print("refinement, %2d steps of each stream: %5d jobs, %s; in all %5d jobs, %s" % (
            span, len(near), hours(seconds(near)), len(full) + len(near), hours(seconds(full) + seconds(near))))
    print("not in the hours: decode, score and hash of each file, loading of the maps, and solve() between the rounds. For 16")
    print("workers the seconds of one job are taken from the pilot with 14 (not measured with 16).")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"pilot": pilot, "pilot-report": pilot_report, "plan": plan, "run": run}
    if what not in actions:
        raise SystemExit(__doc__)
    if what == "run" and sys.argv[2:]:
        raise SystemExit("run takes no argument: it is one run of the eight materials")
    actions[what]()
