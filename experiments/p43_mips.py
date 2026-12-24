"""P43: mip levels made from the decoded level 0 of a v3c file, against the levels that the file decodes by itself.

Why: a v3c file has grids for all 12 mip levels and a second decoder for levels 2 and smaller. P42 (AVIF) stored level 0
only, because a device can make the small levels from it. A note of 15 Dec 2026 (Codex, an exploratory check with no rule)
says that this is also better for v3c: levels made from the decoded level 0 are nearer to the reference than the levels
of the file. If that is true, the small-level grids and the second decoder cost bytes and give nothing back, for every
use that decodes the whole of level 0. Henry asked for this test on 25 Dec 2026 and gave the lines. CPU only, on the
Mac. No new training. No time measured here is a result.

WHAT IS COMPARED. The eight files out/p36c_<key>_v3c, seed 0 (records p0012, p0014, ... p0026), 2048x2048. For each level k from
1 to 5:
  own     level k as the file decodes it (LayeredMipCodec.decode_level(k), PyTorch, 8 bits)
  made    level k made from the file's decoded level 0, 8 bits, with a mip filter. Nothing else of the file is read.
  gain    PSNR(made) - PSNR(own), in dB, over the eight channels (ntc.metrics.psnr), both against the same reference level.
          Above 0: the made level is better.

THE FILTER. Two filters, because "the correct filter for each map" has two meanings. Both make level k from the 8-bit level k-1
with a 2x2 box average, and both scale each normal back to length 1 after the average.
  stored  the filter of the reference chain of this repo (ntc.mips.build_mips): color, roughness and AO are averaged as the stored
          values. Every table of the repo, and the training of these files, has this chain as its target. It is the only
          filter for which own and made have the same target, so THE RULE USES THIS ONE. It is also the filter of the note.
  light   the filter that a renderer wants: color is turned from sRGB to linear light, averaged, and turned back (as the
          GPU does for an sRGB texture). Roughness and AO are linear data: averaged as stored. Each of the four normals is
          first scaled to length 1, then they are averaged and scaled again.
          The file was not trained for this chain, so its own levels cannot match it. Two figures are given:
            gain_each  PSNR(made with light, the light chain of the uncompressed maps) - PSNR(own, the stored chain).
                       Each way against its own target. This is the fair one.
            gain_light both against the light chain. It says what a renderer that wants light sees. Not fair to the file.
  Roughness: a renderer can also move the lost normal detail into the roughness (Toksvig, LEAN). Not tested.

THE RULE, written on 25 Dec 2026 before any mip level was made from these files in this experiment.
  With the filter "stored", for each of the levels 1 to 5: the median of the gain over the eight materials (the mean of the 4th and the
  5th value), and the smallest gain of a material.
    YES   the median is above 0.5 dB on each of the levels 1 to 5, AND no material has a gain below -1.0 dB on any of these levels.
    NO    all other cases.
  YES means: on these eight, a v3c file loses nothing that matters when it stores level 0 only and the device makes the rest.
  NO means: that is not true for every material, and the report says on which level and material it fails. The word is about
  quality only. The cost of making a far tile is a separate part (scripts/p43_cost.py) and can rule the idea out alone.
  The word with "light" (gain_each, the same lines) is given next to it. If the two words are different, the first line of the
  report says so. The run is one time. If a fault is found after the first result, the fault, the old result and the new
  result are all reported.

THE NOTE IS SEEN DATA. The note of 15 Dec used the same eight files, the same seed and the same filter. It gives the medians
+1.48, +5.27, +4.82, +1.39 and +1.96 dB for the levels 1 to 5, and made is better on 8, 8, 8, 5 and 5 of the 8. So the first half of
the rule (the medians) is known before this test, and it is no test of anything: if the note is right, it holds. What nobody
has written down is the size of the losses (three materials lose at level 4 and three at level 5), all results with "light",
and the cost. A YES here is not a confirmation on new data. The recipe was developed on these eight materials too. A clean
test needs held-out materials (the 30 of P31), whose files are not on this Mac.

THE CHECKS, before the word. If one fails, the run stops until the cause is known.
  1  Own levels 0 to 5 are within 0.01 dB of the record of each file.
  2  The note is made again: the five medians to two decimals and the five counts. If it does not match, the cause is found and reported.
  3  "stored" gives the same bytes as ntc.mips.build_mips, on the reference and on the decoded level 0, on every level.
  4  Made from the uncompressed level 0, every level is equal to the reference (no error of the path itself).
  5  Levels 0 and 1 of the file do not change when every grid after the first of each layer, and the second decoder, are noise.
     So a file without them can still give levels 0 and 1.

ALSO REPORTED, whatever they show. None of these changes the word.
  - Each material and level, with the PSNR of own and made, and the gain for each map (color, normal, roughness, AO) and the normal angle.
  - Levels 6 to 11 (32x32 and smaller): a file without the grids must make them too.
  - Mips 2 to 5 made from the decoded level 1. Level 1 is in the same grids as level 0 and has a quarter of the texels, so it is the
    cheaper source for a far tile.
  - The file size without the small-level grids and the second decoder, for v3c and v3sc, and each pair of grids by itself.
  - The comparison with Basis and AVIF at the same level-0 PSNR when both sides store level 0 only (from the records of P37 and
    P42, no new encode).
  - The cost of a far tile: how many texels of level 0 (or 1) the device must decode for one 64x64 tile of level k, the time on the
    M5 Pro and the iPhone from the measured decode times (P34, P38), the memory if small levels stay in memory instead, and
    the three camera moves of scripts/cache_sim.py.
  - RTXNTC gets the same treatment only from saved decodes. On 25 Dec none exists on this Mac (three .ntc files of Rock035, no
    images; ntc-cli needs an NVIDIA GPU). So this part is a script and a brief for a pod, and not a result. Until it is done,
    no line may say that made levels are an advantage of v3c over RTXNTC: they can help RTXNTC as much or more.

WHAT I EXPECT (guesses, written before the run, by Claude Opus 5.6). I know the note, the records of the eight files (own
levels 0 to 5) and the bytes of P42.
  - The word: NO. The medians hold, because they are seen data. A material loses more than 1 dB at level 4 or 5.
  - The largest loss is 1.5 to 4 dB. The materials that lose are the ones whose own small levels are far above their level 0:
    Fabric061, Ground054 and Hutong wall. No material loses at levels 1 to 3 (seen: 8 of 8 gain).
  - The losses come from the normal more than from the color.
  - light: each median of gain_each is within 0.3 dB of "stored", and the word is the same.
  - Mips from level 1 are 0.5 to 2 dB worse than from level 0 at the median, and still better than own at levels 2 and 3.
  - Levels 6 to 11: own is better on most of them.
  - Size: 13.7% less (known from P42). Basis with level 0 only against v3c with level 0 only: 1.7 to 1.9 times at the median, where
    whole chains give 2.09.
  - Far tiles: one 64x64 tile of level 4 from level 0 takes more than 10 ms on the iPhone, so making far tiles on demand is not
    usable there, and the small levels must stay in memory. If levels 2 and smaller stay as plain 8-bit texels, they take
    more memory than the whole v3c file.

THE RESULT, added on 25 Dec 2026 after the one run (results/made_mips.json, results/figures/made_mips_table.md). All five checks
passed; the note is made again to two decimals, with the same counts. A second calculation with separate filter and PSNR code
gives the same 15 gains on three materials (WoodFloor051, Fabric061, Tiles101).
  The word: NO. The medians are the seen ones (+1.48, +5.27, +4.82, +1.39, +1.96 dB). Two materials lose more than 1 dB:
    WoodFloor051 -2.26 dB at level 4 and -4.29 at level 5, Fabric061 -2.20 and -3.28. Ground054 loses 0.18 and 0.32 dB, inside the limit.
    With "light" (gain_each) the word is also NO, with the same two materials.
  Where they lose: Fabric061 in roughness (-6.9 and -8.4 dB for that map). WoodFloor051 in all four maps, color adds the most error.
  Levels 1 to 3: made is better on 8 of 8. The smallest gain is +0.74 dB (WoodFloor051, level 3).
  The size of a loss in absolute terms: the made levels of the two losers are at 51.3 to 56.6 dB, and their level 0 is at 35.2 and
    46.8 dB. This does not change the word. No picture was compared.
  From level 1 in place of level 0: medians +4.20, +3.41, +0.66, +1.32 dB for the levels 2 to 5, the same two materials below -1 dB.
  Size and cost (scripts/p43_cost.py, results/figures/far_tile_cost_table.md): 2,113,840 bytes, 13.7% less. Basis / v3c with level 0
    only on both sides: 1.81 at the median (whole chains 2.09). One level-4 tile from level 0: 13.8 ms on the iPhone, computed
    from the measured decode time, without the filter; its own grids: 0.054 ms.
  Guesses that were right: the word, no loss at levels 1 to 3, "light" within 0.3 dB (0.13 at the most), the size, Basis 1.7 to 1.9,
    the far tile above 10 ms, levels 2 and smaller as plain texels (2.80 MB) larger than the whole file (2.45 MB).
  Guesses that were wrong: the largest loss (1.5 to 4 dB; it is 4.29). The losers: I named Fabric061, Ground054 and Hutong wall, and
    not WoodFloor051; Hutong wall gains on every level. The losses do not come from the normal. Levels 6 and 7: made is better on 6 of 8,
    not own. From level 1 the median step at level 5 is 0.49 dB, just below my 0.5 to 2.
  Seen after the result, so an idea and not a result: a file without the grids of levels 2 and 3 only, with the grids from level 4 on
    and the second decoder, is 2,187,328 bytes, 10.7% less, and has no loss on any of the levels 1 to 5 of these eight. It needs its own rule
    and held-out materials.
"""


# ---- the code ----------------------------------------------------------------------------------------------------------
# Usage, from the repo root (Mac, PyTorch on the CPU). WORKERS (default 4) is the number of files decoded at the same time.
#   p43_mips.py check      checks 1 to 5 on the eight files; writes results/made_mips_checks.json
#   p43_mips.py run        needs that file with every check passed; writes results/made_mips.json, then the report. One time.
#   p43_mips.py report     the table from results/made_mips.json alone; writes results/figures/made_mips_table.md
#   p43_mips.py selftest   small checks with no real file
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)

from ntc import metrics, mip_filters as mf                              # noqa: E402

CHECKS, OUT, TABLE = "results/made_mips_checks.json", "results/made_mips.json", "results/figures/made_mips_table.md"
RECORDS = {"hutong_wall": "p0016", "acg_tiles101": "p0012", "acg_ground054": "p0018", "acg_woodfloor051": "p0020",
           "acg_fabric061": "p0022", "acg_rock035": "p0014", "acg_bark012": "p0024", "standin_bricks": "p0026"}
NOTE_MEDIANS = {1: 1.48, 2: 5.27, 3: 4.82, 4: 1.39, 5: 1.96}
NOTE_COUNTS = {1: 8, 2: 8, 3: 8, 4: 5, 5: 5}
NAMES_OF_CHECKS = {"1": "own levels 0 to 5 are within 0.01 dB of the record", "2": "the note again: five medians and five counts",
                   "3": "stored gives the bytes of ntc.mips.build_mips",
                   "4": "from the uncompressed level 0 every level is the reference",
                   
                   "5": "levels 0 and 1 do not read the later grids or the second decoder"}
MAPS = ("color", "normal", "roughness", "ao")


def jobs_of_the_rule():
    """The eight files of the rule: material, name, folder, record."""
    import p37_transcode as p37
    import p39_flip as p39
    jobs = []
    for material in p37.KEYS:
        record = p37.record_of(material)
        assert record["run_id"] == RECORDS[material] and record["seed"] == 0, "%s: record %s, seed %s; the rule names %s" % (
            material, record["run_id"], record["seed"], RECORDS[material])
        jobs.append({"material": material, "name": p39.name(material), "folder": p37.folder_of(material), "record": record})
    return jobs


def reference_of(job):
    """The reference chain of the repo. A test gives job["level0"] in place of a material."""
    from ntc.mips import build_mips
    if "level0" in job:
        return build_mips(job["level0"])
    import p39_flip as p39
    return p39.reference(job["material"])


def folder_sha(folder):
    h = hashlib.sha256()
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and not name.startswith("."):
            with open(path, "rb") as f:
                h.update(("%s %s\n" % (name, hashlib.file_digest(f, "sha256").hexdigest())).encode())
    return h.hexdigest()


def load_file(folder):
    from ntc import mip_layers_container
    return mip_layers_container.load(folder)


def noise_check(folder, before):
    """Check 5: every table row after the first grid of each layer, and the second decoder, become noise. Levels 0 and 1
    must not change. Level 2 must change, or the noise reached nothing. before: the decoded levels 0, 1 and 2."""
    import torch
    model = load_file(folder)
    torch.manual_seed(0)
    with torch.no_grad():
        for table, parts in zip(model.tables, model.segments):
            first, end, _ = parts[0]
            assert first == 0, "the first grid is not the first part of the table"
            table[end:] = torch.rand_like(table[end:])
        assert model.mlp_far is not None, "%s has no second decoder" % folder
        for p in model.mlp_far.parameters():
            p.copy_(torch.randn_like(p))
    same = [bool(np.array_equal(model.decode_level(k), before[k])) for k in (0, 1)]
    reached = not np.array_equal(model.decode_level(2), before[2])
    return {"level0_unchanged": same[0], "level1_unchanged": same[1], "level2_changed": bool(reached),
            "passed": all(same) and bool(reached)}


def worker_start(threads):
    import torch
    torch.set_num_threads(threads)


def check_one(job):
    """The checks that need one file. The gains of this material are for check 2 only: the caller keeps medians and counts."""
    ref = reference_of(job)
    model = load_file(job["folder"])
    own = [model.decode_level(k) for k in range(6)]
    off = [abs(metrics.psnr(ref[k], own[k]) - job["record"]["mips"][k]["psnr_all"]) for k in range(6)]
    from ntc.mips import build_mips
    same = all(len(a) == len(b) and all(x.tobytes() == y.tobytes() and x.shape == y.shape for x, y in zip(a, b))
               for a, b in ((mf.stored(ref[0]), build_mips(ref[0])), (mf.stored(own[0]), build_mips(own[0]))))
    path = mf.stored(ref[0])
    exact = len(path) == len(ref) and all(np.array_equal(a, b) for a, b in zip(path, ref))
    made = mf.stored(own[0])
    gain = {k: metrics.psnr(ref[k], made[k]) - metrics.psnr(ref[k], own[k]) for k in mf.WORD_LEVELS}
    return {"material": job["material"], "folder_sha": folder_sha(job["folder"]), "largest_off": max(off),
            "same_as_build_mips": same, "reference_again": exact, "noise": noise_check(job["folder"], own[:3]), "gain": gain}


def run_all(function, jobs, workers):
    if workers <= 1:
        worker_start(min(4, os.cpu_count() or 1))
        return [function(job) for job in jobs]
    from concurrent.futures import ProcessPoolExecutor
    threads = max(1, min(4, (os.cpu_count() or 1) // workers))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    with ProcessPoolExecutor(workers, initializer=worker_start, initargs=(threads,)) as pool:
        return list(pool.map(function, jobs))


def write_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", newline="\n") as f:
        json.dump(data, f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)


def check(jobs=None, workers=None):
    jobs = jobs if jobs is not None else jobs_of_the_rule()
    workers = workers or int(os.environ.get("WORKERS", "4"))
    if os.path.exists(CHECKS):                                          # a check that fails must not leave an old pass
        os.remove(CHECKS)
    rows = run_all(check_one, jobs, workers)
    note_fault, medians, counts = None, {}, {}
    try:
        figures = mf.level_figures({r["material"]: r["gain"] for r in rows})
        medians = {k: figures[k]["median"] for k in mf.WORD_LEVELS}
        counts = {k: figures[k]["above"] for k in mf.WORD_LEVELS}
    except ValueError as fault:
        note_fault = str(fault)
    note_ok = (note_fault is None and all(round(medians[k], 2) == NOTE_MEDIANS[k] for k in mf.WORD_LEVELS)
               and all(counts[k] == NOTE_COUNTS[k] for k in mf.WORD_LEVELS))
    passed = {"1": all(r["largest_off"] <= 0.01 for r in rows), "2": note_ok,
              "3": all(r["same_as_build_mips"] for r in rows), "4": all(r["reference_again"] for r in rows),
              "5": all(r["noise"]["passed"] for r in rows)}
    extra = {"1": "largest difference %.5f dB" % max(r["largest_off"] for r in rows),
             "2": note_fault or "medians %s dB (note %s), made is better on %s (note %s)" % (
                 " ".join("%+.2f" % medians[k] for k in mf.WORD_LEVELS), " ".join("%+.2f" % v for v in NOTE_MEDIANS.values()),
                 " ".join(str(counts[k]) for k in mf.WORD_LEVELS), " ".join(map(str, NOTE_COUNTS.values()))),
             "3": "on %d files" % len(rows), "4": "on %d files" % len(rows), "5": "on %d files" % len(rows)}
    for k in sorted(passed):
        print("check %s  %s  %s: %s" % (k, "PASS" if passed[k] else "FAIL", NAMES_OF_CHECKS[k], extra[k]))
    write_json(CHECKS, {"passed": all(passed.values()), "checks": passed,
                        "note": {"medians": medians, "counts": counts, "fault": note_fault},
                        "largest_off_db": max(r["largest_off"] for r in rows),
                        "noise": {r["material"]: r["noise"] for r in rows},
                        "folders": {r["material"]: r["folder_sha"] for r in rows}})
    print("%s; wrote %s" % ("all checks passed" if all(passed.values()) else "A CHECK FAILED: the run stops", CHECKS))
    return all(passed.values())


def run_one(job):
    """All numbers of one file. Every level of the file is decoded."""
    t0 = time.time()
    ref = reference_of(job)
    model = load_file(job["folder"])
    own = [model.decode_level(k) for k in range(model.n_levels)]
    assert len(own) == len(ref)
    levels = mf.score(ref, mf.light(ref[0]), own)
    print("decoded and scored %s in %.0f s" % (job["material"], time.time() - t0), flush=True)    # no time here is a result
    return {"material": job["material"], "name": job["name"], "record": job["record"]["run_id"], "folder": job["folder"],
            "levels": levels}


def words_of(records):
    return {"stored": mf.word(mf.gains(records, "stored")), "light_gain_each": mf.word(mf.gains(records, "gain_each"))}


def run(jobs=None, workers=None):
    jobs = jobs if jobs is not None else jobs_of_the_rule()
    workers = workers or int(os.environ.get("WORKERS", "4"))
    if os.path.exists(OUT):
        raise SystemExit("%s is there. The run is one time. After a fault: keep the old file (new name) and report both." % OUT)
    if not os.path.exists(CHECKS):
        raise SystemExit("%s is not there: run `check` first" % CHECKS)
    done = json.load(open(CHECKS))
    if done.get("passed") is not True:
        raise SystemExit("%s does not say that every check passed: the run stops" % CHECKS)
    changed = [j["material"] for j in jobs if done["folders"].get(j["material"]) != folder_sha(j["folder"])]
    if changed:
        raise SystemExit("these folders are not the ones that `check` passed: %s" % " ".join(changed))
    records = {r["material"]: r for r in run_all(run_one, jobs, workers)}
    write_json(OUT, {"words": words_of(records), "checks": done["checks"], "materials": records})
    print("wrote", OUT)
    report()


# ---- the report: from the JSON file alone -------------------------------------------------------------------------------
def num(v, gain=True):
    """A cell. None is an exact level. A gain below the limit of the rule has a star, so a rounded -1.00 is not read wrong."""
    if v is None:
        return "exact"
    return ("%+.2f" % v + ("*" if v < mf.MIN_GAIN else "")) if gain else "%.2f" % v


def md(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"] \
        + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def spread(records, key, levels):
    """One row per level: median, smallest, largest, count above 0, and how many exact cells are not in the numbers."""
    table, rows = mf.gains(records, key, levels), []
    for k in levels:
        all_values = [table[m][k] for m in table]
        v = [x for x in all_values if x is not None]
        exact = len(all_values) - len(v)
        rows.append([str(k)] + ([num(mf.median(v)), num(min(v)), num(max(v)), "%d of %d" % (sum(x > 0 for x in v), len(v))]
                                if v else ["exact", "exact", "exact", "-"]) + [str(exact)])
    return md(["level", "median dB", "smallest", "largest", "made better", "exact, left out"], rows)


def grid(records, key, levels):
    table = mf.gains(records, key, levels)
    return md(["material"] + ["level %d" % k for k in levels],
              [[r["name"]] + [num(table[m][k]) for k in levels] for m, r in records.items()])


def map_values(records, k, key):
    """{material: gain of one map (or the normal angle) at level k}, None where a side is exact."""
    return {m: mf.diff(r["levels"][k]["maps"]["made"][key], r["levels"][k]["maps"]["own"][key]) for m, r in records.items()}


def map_tables(records):
    out, rows = [], []
    for name in MAPS:
        for k in mf.WORD_LEVELS:
            v = map_values(records, k, "psnr_" + name)
            have = {m: x for m, x in v.items() if x is not None}
            low = min(have, key=have.get) if have else None
            rows.append([name, str(k)] + ([num(mf.median(have.values())), num(have[low]), records[low]["name"]] if have else
                                          ["exact", "exact", "-"]) + [str(len(v) - len(have))])
    out += ["### Gain of each map (PSNR of made minus own, dB)", ""]
    out += md(["map", "level", "median", "smallest", "material of the smallest", "exact, left out"], rows)
    out += ["### Mean normal angle in degrees: own / made (smaller is better)", ""]
    out += md(["material"] + ["level %d" % k for k in mf.WORD_LEVELS],
              [[r["name"]] + ["%.2f / %.2f" % (r["levels"][k]["maps"]["own"]["normal_angle_deg"],
                                               r["levels"][k]["maps"]["made"]["normal_angle_deg"]) for k in mf.WORD_LEVELS]
               for r in records.values()])
    rows = []
    for m, r in records.items():
        for k in mf.WORD_LEVELS:
            gain = r["levels"][k]["gain"]
            if not gain < mf.MIN_GAIN:
                continue
            own, made = r["levels"][k]["maps"]["own"], r["levels"][k]["maps"]["made"]
            drop = {n: mf.diff(made["psnr_" + n], own["psnr_" + n]) for n in MAPS}
            low = min((n for n in MAPS if drop[n] is not None), key=drop.get, default=None)

            def error(side, n):
                v = side["psnr_" + n]
                return (0.0 if v is None else 10.0 ** (-v / 10.0)) * (3 if n in ("color", "normal") else 1) / 8.0
            added = max(MAPS, key=lambda n: error(made, n) - error(own, n))
            rows.append([r["name"], str(k), num(gain), "%s %s" % (low, num(drop[low])) if low else "-", added])
    out += ["### The cells below %.1f dB" % mf.MIN_GAIN, ""]
    if rows:
        out += md(["material", "level", "gain", "worst map (dB)", "map that adds the most squared error"], rows)
    else:
        out += ["None.", ""]
    return out


def table_text(data):
    records, words = data["materials"], data["words"]
    assert words == words_of(records), "the words of the file do not follow from its numbers"
    a, b = words["stored"], words["light_gain_each"]
    if a != b:
        first = "THE TWO WORDS ARE DIFFERENT: stored %s (the rule uses this one), light (gain_each) %s." % (a, b)
    else:
        first = "THE WORD (filter stored): %s. With the filter light (gain_each): %s." % (a, b)
    lv = list(mf.WORD_LEVELS)
    out = [first, "", "# P43: mip levels made from the decoded level 0 against the levels of the file", "",
           "Gain: PSNR of the made level minus PSNR of the own level, over the eight channels, in dB. Above 0: the made level is",
           "better. A star marks a gain below %.1f dB. The rule: experiments/p43_mips.py." % mf.MIN_GAIN, "",
           "## Filter stored (the rule)", ""]
    out += spread(records, "stored", lv)
    figures = mf.level_figures(mf.gains(records, "stored"))
    out += ["Levels with a median not above %.1f dB: %s." % (mf.MIN_MEDIAN, ", ".join(str(k) for k in lv
            if not figures[k]["median"] > mf.MIN_MEDIAN) or "none")]
    fails = ["%s level %d (%+.4f dB)" % (r["name"], k, r["levels"][k]["gain"]) for r in records.values() for k in lv
             if r["levels"][k]["gain"] < mf.MIN_GAIN]
    out += ["Material and level below %.1f dB: %s." % (mf.MIN_GAIN, ", ".join(fails) or "none"), "", "### Each material", ""]
    out += grid(records, "stored", lv)
    out += ["### PSNR: own / made, dB", ""]
    out += md(["material", "level 0 (own)"] + ["level %d" % k for k in lv],
              [[r["name"], num(r["levels"][0]["own_psnr"], False)]
               + ["%s / %s" % (num(r["levels"][k]["own_psnr"], False), num(r["levels"][k]["made_psnr"], False)) for k in lv]
               for r in records.values()])
    out += map_tables(records)
    out += ["## Mips 2 to 5 made from the decoded level 1 (filter stored)", "", "Gain against the own level:", ""]
    out += spread(records, "from1", lv[1:]) + grid(records, "from1", lv[1:])
    out += ["Made from level 1 minus made from level 0, dB:", ""]
    out += md(["material"] + ["level %d" % k for k in lv[1:]],
              [[r["name"]] + [num(mf.diff(r["levels"][k]["from1"]["psnr"], r["levels"][k]["made_psnr"]), False) for k in lv[1:]]
               for r in records.values()])
    titles = (("gain_each", "gain_each: made (light) against the light reference, minus own against the stored reference"),
              ("gain_light", "gain_light: both against the light reference. Not fair to the file"))
    for key, text in titles:
        out += ["## Filter light, %s" % text, ""] + spread(records, key, lv) + grid(records, key, lv)
    small = list(range(lv[-1] + 1, min(len(r["levels"]) for r in records.values())))
    if small:
        out += ["## Levels %d to %d (%d texels on a side and smaller), filter stored" % (
            small[0], small[-1], records[next(iter(records))]["levels"][small[0]]["size"]), ""]
        out += spread(records, "stored", small) + grid(records, "stored", small)
    out += ["## What this test does not say", "",
            "- These are the eight development materials. The recipe was developed on them.",
            "- One seed.",
            "- The medians of the filter stored were seen before this test (the note of 15 December). They are no new evidence.",
            "- Quality is PSNR on the stored 8-bit values. No rendered picture is compared.",
            "- RTXNTC did not get the same treatment here. So no line may say that made levels are an advantage of v3c over it.",
            "- The cost of making the levels is not here. It is in scripts/p43_cost.py.", ""]
    return "\n".join(out)


def report():
    if not os.path.exists(OUT):
        raise SystemExit("%s is not there: run `run`" % OUT)
    with open(OUT) as f:
        text = table_text(json.load(f))
    os.makedirs(os.path.dirname(TABLE) or ".", exist_ok=True)
    with open(TABLE, "w", newline="\n") as f:
        f.write(text)
    print(text)


def selftest():
    rng = np.random.default_rng(0)
    level0 = rng.integers(0, 256, (16, 16, 8), dtype=np.uint8)
    from ntc.mips import build_mips
    a, b = mf.stored(level0), build_mips(level0)
    assert len(a) == len(b) == 5 and all(np.array_equal(x, y) for x, y in zip(a, b))
    print("ok   stored equals ntc.mips.build_mips")
    table = {"m%d" % i: {k: 0.5 for k in mf.WORD_LEVELS} for i in range(8)}
    assert mf.word(table) == "NO"
    table = {m: {k: 0.51 for k in v} for m, v in table.items()}
    assert mf.word(table) == "YES"
    table["m0"][5] = -1.0001
    assert mf.word(table) == "NO"
    print("ok   the word at its two limits")
    print("selftest passed")


def main(argv):
    modes = {"check": check, "run": run, "report": report, "selftest": selftest}
    if len(argv) != 1 or argv[0] not in modes:
        raise SystemExit("usage: p43_mips.py %s" % " | ".join(modes))
    if argv[0] != "selftest":
        os.chdir(ROOT)                                                  # every path of this file is from the repo root
    if argv[0] == "check":
        sys.exit(0 if check() else 1)
    modes[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
