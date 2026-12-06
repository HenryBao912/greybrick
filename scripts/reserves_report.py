"""The test on the reserve materials (P20): codec A v2 and the headline recipe against RTXNTC and against ASTC -exhaustive.

Usage: scripts/reserves_report.py          the table, from the records of experiments/p20_reserves.py
       scripts/reserves_report.py hutong   the same table for six surfaces of the scene Hutong After Rain (P26), with SEEDS=0.
                                           Writes results/figures/hutong_table.md and results/hutong_report.json.
       scripts/reserves_report.py bench30  the same table for the 30 benchmark materials (P21): v2 from the records of
                                           experiments/p21_bench30_v2.py (names p21_<id>_v2[_seed<N>]), the headline recipe
                                           from experiments/p17_bench30.py (names p17_bench30_<id>_d2[_seed<N>]). This is
                                           NOT a clean test: the benchmark results of the headline recipe were known when
                                           v2 was designed. Env SEEDS (default "0 1 2") names the seeds that both codecs
                                           use, for example SEEDS=0 after the first pass of P21. Writes
                                           results/figures/bench30_v2_table.md and results/bench30_v2_report.json.
       scripts/reserves_report.py check    the same rules on Tiles101 and Rock035 of the development set (the P19 records of
                                           the candidate recipe and the headline runs). Printed only; it writes no file.
                                           It is a test of this script, not a result.
Reads
  textures/bench30/selection.json            the reserves, in order
  textures/bench30/reserves_download.json    which reserves passed the download check (scripts/fetch_reserves.py)
  results/runs.jsonl, results/runs_pc.jsonl  codec A: names p20_<id>_v2[_seed<N>] (v2) and p20_<id>_d2[_seed<N>] (headline)
  results/astc_layout_runs.jsonl             ASTC -exhaustive, the nine textures of the five layouts (experiments/p18_astc_layouts.py)
  results/rtxntc_int8_runs.jsonl             RTXNTC, six rates; each .ntc file scored with the FP8 and with the INT8 weights
All are full mip chains at 2048, scored by ntc.metrics.evaluate against the same reference chain. Chain bpp = all bits of
all levels / texels of level 0.

The primary outcome, fixed before any run on the reserves:
  codec A v2 minus RTXNTC (INT8 weights) at level 0, at v2's chain memory, RTXNTC on a straight line between its two
  nearest rates: the median and the mean over the materials, and the count above, below and level (under 0.2 dB).
Second: v2 against ASTC (the best of all 540 mixes of the five layouts): level 0 at equal chain memory, and the memory ratio.
The headline recipe is given in the same way, each codec at its own chain memory.

The rules are the ones of scripts/bench30_report.py; its functions are imported.
  A codec A value of a material is the mean of seeds 0, 1 and 2. Against ASTC the rules are applied per seed, then the mean.
  Against ASTC: equal chain memory = ASTC's best mix whose mip-0 bpp is at most 0.75 x 1.01 x the chain bpp; equal quality =
  ASTC's cheapest mix (by chain bpp) whose level-0 PSNR reaches the codec's. If no mix reaches it, the ratio is a lower
  bound from ASTC's largest mix and is marked ">".
  Against RTXNTC: the level PSNR of RTXNTC at the codec's chain bpp on a straight line between two rates; equal quality =
  the chain bpp at which that line reaches the codec's level-0 PSNR / the codec's chain bpp. Under 0.2 dB (LEVEL of
  scripts/rtxntc_report.py) the two are called level.
A material is in a comparison when it has every record of that comparison: three seeds of the codec, and the six RTXNTC
rates or the 54 ASTC encodes. The table says how many materials each line has and which are missing. A name that has
more than one record stops the script: the report does not choose between two runs.
Writes results/figures/reserves_table.md and results/reserves_report.json.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astc_layouts_report import mixes_of  # noqa: E402
from bench30_report import BEST, astc_fields, mean, med, rate_points, stats, versus  # noqa: E402
from rtxntc_report import LEVEL  # noqa: E402

RUN_FILES = ["results/runs.jsonl", "results/runs_pc.jsonl"]
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "0 1 2").split())
SEED_TEXT = "three seeds" if len(SEEDS) == 3 else "seed%s %s" % ("" if len(SEEDS) == 1 else "s", ", ".join(str(x) for x in SEEDS))
MAPS = ("psnr_color", "psnr_normal", "psnr_roughness", "psnr_ao")
CODECS = ("v2", "headline")
LABEL = {"v2": "codec A v2", "headline": "codec A, headline recipe"}
ALL_MIXES = 540          # the five layouts of scripts/astc_layouts_report.py, six block sizes per texture
RATES = 6
seed_part = lambda s: "_seed%d" % s if s else ""  # noqa: E731
# The names of the runs of a material. The test, and the check on two development materials.
TEST_NAMES = {"v2": lambda key, s: "p20_%s_v2%s" % (key, seed_part(s)), "headline": lambda key, s: "p20_%s_d2%s" % (key, seed_part(s))}
CHECK_NAMES = {"v2": lambda key, s: "p19_%s_mix62%s_h64-48-32_far2_hd0.6-0.15" % (key, seed_part(s)),
               "headline": lambda key, s: "p12_6_chain_%s_d2%s" % (key, seed_part(s))}
CHECK_ASSETS = ["Tiles101", "Rock035"]
HUTONG_NAMES = {"v2": lambda key, s: "p26_%s_v2%s" % (key, seed_part(s)), "headline": lambda key, s: "p26_%s_d2%s" % (key, seed_part(s))}
HUTONG_SURFACES = ["BrickPavement02", "CrackedConcrete", "GreyRoofTiles", "LargeGreyTiles", "RockTileFloor", "WoodPeelingPaint"]
HUTONG_NO_AO = ["GreyRoofTiles", "LargeGreyTiles", "WoodPeelingPaint"]
BENCH_NAMES = {"v2": lambda key, s: "p21_%s_v2%s" % (key, seed_part(s)), "headline": lambda key, s: "p17_bench30_%s_d2%s" % (key, seed_part(s))}


def lines_of(path):
    return [json.loads(line) for line in open(path) if line.strip()] if os.path.exists(path) else []


def codec_runs(by_name, names):
    """The three seed runs of one codec on one material, or None if one is missing. Stops on a name with two records."""
    twice = [n for n in names if len(by_name.get(n, [])) > 1]
    if twice:
        sys.exit("more than one record has the name %s (%s). The report does not choose between two runs." % (
            twice[0], ", ".join("%s in %s" % (r["run_id"], path) for path, r in by_name[twice[0]])))
    if any(n not in by_name for n in names):
        return None
    return [by_name[n][0][1] for n in names]


def codec_row(runs, mixes, int8_points, fp8_points):
    """One codec on one material: the seed means, and the rules against ASTC and against RTXNTC."""
    bpp = mean([r["bpp"] for r in runs])
    level = [mean([r["mips"][k]["psnr_all"] for r in runs]) for k in range(6)]
    row = {"bpp": bpp, "runs": [r["run_id"] for r in runs], "seeds": [r["seed"] for r in runs], "level": level,
           "level0_per_seed": [r["psnr_all"] for r in runs], "maps": {m: mean([r[m] for r in runs]) for m in MAPS},
           "seconds": [r["seconds"] for r in runs],
           "device": sorted({r["device"] + (", torch %s" % r["config"]["env"]["torch"] if "env" in r["config"] else "") for r in runs}),
           "batch": sorted({r["config"]["batch"] for r in runs}), "scored_from_files": all("measured_from" in r for r in runs),
           "astc": None, "int8": None, "fp8": None}
    if mixes:
        per_seed = [astc_fields({BEST: mixes}, r["bpp"], [m["psnr_all"] for m in r["mips"]])[BEST] for r in runs]
        gain = mean([s["gain"] for s in per_seed])
        row["astc"] = {"gain": gain, "astc0": level[0] - gain, "above": [s["above"] for s in per_seed],
                       "ratio": mean([s["ratio"] for s in per_seed]), "ratio_per_seed": [s["ratio"] for s in per_seed],
                       "bound": any(s["bound"] for s in per_seed), "mix": sorted({s["mix"] for s in per_seed})}
    for which, points in (("int8", int8_points), ("fp8", fp8_points)):
        if points:
            v = versus(points, bpp, level)
            v["by_level"] = [a - b for a, b in zip(level, v["line"])] if v["line"][0] is not None else None
            row[which] = v
    return row


def material_row(asset, names, by_name, layout_records, ntc_records, prefix="acg_"):
    key, material = asset.lower(), prefix + asset.lower()
    mixes = mixes_of(layout_records, material)
    mixes = mixes if len(mixes) == ALL_MIXES else None
    mine = [r for r in ntc_records if r["material"] == material]
    complete = len({r["requested_bpp"] for r in mine}) == RATES
    sets = {BEST: mixes} if mixes else {}
    int8 = rate_points(mine, sets, lambda r: r["int8"]["mips"]) if complete else None
    fp8 = rate_points(mine, sets, lambda r: r["mips"]) if complete else None
    row = {"asset": asset, "material": material, "kind": re.sub(r"\d+[A-Z]?$", "", asset), "has_astc": bool(mixes),
           "has_rtxntc": complete, "ntc_int8": int8, "ntc_fp8": fp8}
    for codec in CODECS:
        runs = codec_runs(by_name, [names[codec](key, s) for s in SEEDS])
        row[codec] = codec_row(runs, mixes, int8, fp8) if runs else None
    return row


def summary_of(rows, codec):
    """The summary lines of one codec. Each list of statistics is min, max, median, mean."""
    s = {}
    for which in ("int8", "fp8"):
        group = [r[codec][which] for r in rows if r[codec] and r[codec][which] and r[codec][which]["diff"] is not None]
        s[which] = {"n": len(group), "materials": [r["asset"] for r in rows if r[codec] and r[codec][which] and r[codec][which]["diff"] is not None]}
        if group:
            s[which].update({
                "diff": stats([v["diff"] for v in group]), "ratio": stats([v["ratio"] for v in group]),
                "wins": {w: sum(v["winner"] == w for v in group) for w in ("codec A", "RTXNTC", "level")},
                "by_level": [stats([v["by_level"][k] for v in group]) for k in range(6)],
                "levels_above": sum(v["a_above_line"] for v in group), "levels_total": 6 * len(group)})
    group = [r[codec]["astc"] for r in rows if r[codec] and r[codec]["astc"]]
    s["astc"] = {"n": len(group), "materials": [r["asset"] for r in rows if r[codec] and r[codec]["astc"]]}
    if group:
        s["astc"].update({"gain": stats([a["gain"] for a in group]), "ratio": stats([a["ratio"] for a in group]),
                          "wins": sum(a["gain"] > 0 for a in group), "bounds": sum(a["bound"] for a in group),
                          "levels_above": sum(sum(a["above"]) for a in group), "levels_total": sum(6 * len(a["above"]) for a in group)})
    return s


def build(assets, names, title, prefix="acg_"):
    by_name = {}
    for path in RUN_FILES:
        for r in lines_of(path):
            by_name.setdefault(r["name"], []).append((path, r))
    layout_records = {(r["material"], r["texture"], r["block"]): r for r in lines_of("results/astc_layout_runs.jsonl")}
    default = lambda r: r["training_steps"] == 100000 and "genmips" not in r["name"]  # noqa: E731  the default recipe only
    ntc_records = [r for r in lines_of("results/rtxntc_int8_runs.jsonl") if default(r)]
    rows = [material_row(a, names, by_name, layout_records, ntc_records, prefix) for a in assets]
    summary = {c: summary_of(rows, c) for c in CODECS}
    both = [r for r in rows if r["v2"] and r["headline"]]
    summary["v2_minus_headline"] = {"n": len(both), "by_level": [stats([r["v2"]["level"][k] - r["headline"]["level"][k] for r in both]) for k in range(6)],
                                    "maps": {m: stats([r["v2"]["maps"][m] - r["headline"]["maps"][m] for r in both]) for m in MAPS}} if both else {"n": 0}
    n = len(assets)
    db = lambda v: "%+.2f to %+.2f dB | %+.2f dB | %+.2f dB" % tuple(v)  # noqa: E731
    xx = lambda v: "%.2fx to %.2fx | %.2fx | %.2fx" % tuple(v)  # noqa: E731
    missing = lambda have: ", ".join(a for a in assets if a not in have) or "none"  # noqa: E731
    first = {c: next((r[c] for r in rows if r[c]), None) for c in CODECS}
    out = ["# " + title, ""]
    p = summary["v2"]["int8"]
    out += ["## The primary outcome", "",
            "Codec A v2 minus RTXNTC (INT8 weights), level 0, at v2's chain memory, RTXNTC on a straight line between two rates."]
    if p["n"]:
        w = p["wins"]
        out += ["**%s%d of %d materials: median %+.2f dB, mean %+.2f dB, range %+.2f to %+.2f dB. v2 above on %d, RTXNTC above on %d, level (under %.1f dB) on %d.**" % (
            "" if p["n"] == n else "NOT COMPLETE. ", p["n"], n, p["diff"][2], p["diff"][3], p["diff"][0], p["diff"][1], w["codec A"], w["RTXNTC"], LEVEL, w["level"])]
    else:
        out += ["**No material has the records of this comparison yet (0 of %d).**" % n]
    out += ["Materials without the records of this comparison: %s." % missing(p["materials"]), ""]
    for c in CODECS:
        if not first[c]:
            continue
        f = first[c]
        out.append("%s: %.3f chain bpp, seeds %s, batch %s, trained on %s, scored %s." % (
            LABEL[c], f["bpp"], ", ".join(str(s) for s in f["seeds"]), ", ".join(str(b) for b in f["batch"]), "; ".join(sorted({d for r in rows if r[c] for d in r[c]["device"]})),
            "from its files" if all(r[c]["scored_from_files"] for r in rows if r[c]) else "from the trained model, with the stored values (no file format yet); the bits are computed"))
    one = next((r for r in ntc_records if any(r["material"] == row["material"] for row in rows)), None)
    if one:
        out.append("RTXNTC: %s, on %s, %d training steps, seed %s, six rates, our mip chain. Each .ntc file is scored two times through the same Vulkan path, with the INT8 and with the FP8 weights." % (
            one["tool_version"], one["gpu"], one["training_steps"], one["seed"]))
    out += ["ASTC: astcenc -exhaustive, the best of all %d block-size mixes of the five texture layouts." % ALL_MIXES,
            "All methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Rules: the docstring of `scripts/reserves_report.py`.", "",
            "## Summary", "", "| | materials | range | median | mean | wins |", "|---|---|---|---|---|---|"]
    for c in CODECS:
        s = summary[c]
        for which, text in (("int8", "INT8"), ("fp8", "FP8")):
            v = s[which]
            if v["n"]:
                out += ["| %s minus RTXNTC (%s), level 0 at its own chain memory | %d of %d | %s | above on %d, RTXNTC above on %d, level on %d; levels 0 to 5 above RTXNTC: %d of %d |" % (
                            LABEL[c], text, v["n"], n, db(v["diff"]), v["wins"]["codec A"], v["wins"]["RTXNTC"], v["wins"]["level"], v["levels_above"], v["levels_total"]),
                        "| RTXNTC (%s) memory for the level-0 quality of %s (above 1: RTXNTC needs more) | %d of %d | %s | |" % (text, LABEL[c], v["n"], n, xx(v["ratio"]))]
        v = s["astc"]
        if v["n"]:
            out += ["| %s against ASTC: level 0 at equal chain memory | %d of %d | %s | above ASTC on %d of %d; levels 0 to 5 above ASTC, all seeds: %d of %d |" % (
                        LABEL[c], v["n"], n, db(v["gain"]), v["wins"], v["n"], v["levels_above"], v["levels_total"]),
                    "| ASTC memory for the level-0 quality of %s | %d of %d | %s | %s |" % (
                        LABEL[c], v["n"], n, xx(v["ratio"]), "%d of the ratios are lower bounds" % v["bounds"] if v["bounds"] else "")]
    v = summary["v2_minus_headline"]
    if v["n"]:
        out.append("| v2 minus the headline recipe, level 0 (v2 has %.3f chain bpp, the headline %.3f) | %d of %d | %s | |" % (
            first["v2"]["bpp"], first["headline"]["bpp"], v["n"], n, db(v["by_level"][0])))
    out.append("")
    for c in CODECS:
        v = summary[c]["int8"]
        if v["n"]:
            out += ["%s minus RTXNTC (INT8) by mip level, median (mean), %d materials: %s." % (
                LABEL[c], v["n"], "; ".join("level %d %+.2f (%+.2f)" % (k, v["by_level"][k][2], v["by_level"][k][3]) for k in range(6)))]
    v = summary["v2_minus_headline"]
    if v["n"]:
        out += ["v2 minus the headline recipe by mip level, median (mean), %d materials: %s." % (
                    v["n"], "; ".join("level %d %+.2f (%+.2f)" % (k, v["by_level"][k][2], v["by_level"][k][3]) for k in range(6))),
                "v2 minus the headline recipe by map at level 0, median (mean): %s." % "; ".join(
                    "%s %+.2f (%+.2f)" % (m[5:], v["maps"][m][2], v["maps"][m][3]) for m in MAPS)]
    out += ["A memory ratio with > or with \"at most\" or \"over\" is a bound; the ranges, medians and means use the bound.", ""]

    f2 = lambda v, form="%.2f": "no record" if v is None else form % v  # noqa: E731

    def need(v):
        return {"": "%.2fx (%.2f bpp)", "under": "at most %.2fx (reached at %.2f bpp, the lowest rate run)",
                "over": "over %.2fx (not reached at %.2f bpp, the highest rate run)"}[v["need_note"]] % (v["ratio"], v["need_bpp"])

    for c in CODECS:
        if not first[c]:
            continue
        out += ["## Per material: %s (%.3f chain bpp) against RTXNTC at the same chain memory" % (LABEL[c], first[c]["bpp"]), "",
                "| material | kind (from the id) | level 0, mean of " + SEED_TEXT + " (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |",
                "|" + "---|" * 11]
        for r in rows:
            a = r[c]
            if not a:
                out.append("| %s | %s | not all runs yet |" % (r["asset"], r["kind"]) + " |" * 8)
                continue
            i, f = a["int8"], a["fp8"]
            head = "| %s | %s | %.2f (%s) | %.2f |" % (r["asset"], r["kind"], a["level"][0], ", ".join(a["runs"]), max(a["level0_per_seed"]) - min(a["level0_per_seed"]))
            if not i or i["diff"] is None:
                out.append(head + " no RTXNTC records |" + " |" * 6)
                continue
            out.append(head + " %.2f | %+.2f | %s | %s | %d of 6 | %s | %s |" % (
                i["line"][0], i["diff"], f2(f["diff"], "%+.2f"), " ".join("%+.2f" % d for d in i["by_level"]), i["a_above_line"], need(i),
                {"codec A": c, "RTXNTC": "RTXNTC", "level": "level"}[i["winner"]]))
        out.append("")
    if any(r[c] and r[c]["astc"] for r in rows for c in CODECS):
        ratio = lambda a: "%s%.2fx" % (">" if a["bound"] else "", a["ratio"])  # noqa: E731
        out += ["## Per material: against ASTC -exhaustive, the best of five layouts", "",
                "| material | v2 level 0 | ASTC level 0 at v2's chain memory | that ASTC mix | v2 over ASTC | ASTC memory for v2's quality | levels 0 to 5 above ASTC, per seed | headline level 0 | headline over ASTC | ASTC memory for the headline's quality |",
                "|" + "---|" * 10]
        for r in rows:
            cells = []
            for c in CODECS:
                a = r[c]
                if not a or not a["astc"]:
                    cells.append(["no record"] * (6 if c == "v2" else 3))
                    continue
                t = a["astc"]
                cells.append(["%.2f" % a["level"][0], "%.2f" % t["astc0"], "; ".join(t["mix"]), "%+.2f" % t["gain"], ratio(t), ", ".join(str(v) for v in t["above"])]
                             if c == "v2" else ["%.2f" % a["level"][0], "%+.2f" % t["gain"], ratio(t)])
            out.append("| %s | %s |" % (r["asset"], " | ".join(cells[0] + cells[1])))
        out.append("")
    if any(r["v2"] and r["headline"] for r in rows):
        out += ["## Per material: v2 minus the headline recipe", "",
                "| material | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 | color | normal | roughness | AO | seconds per run, v2 | headline |", "|" + "---|" * 13]
        for r in rows:
            a, b = r["v2"], r["headline"]
            if a and b:
                out.append("| %s | %s | %s | %.0f | %.0f |" % (
                    r["asset"], " | ".join("%+.2f" % (x - y) for x, y in zip(a["level"], b["level"])),
                    " | ".join("%+.2f" % (a["maps"][m] - b["maps"][m]) for m in MAPS), med(a["seconds"]), med(b["seconds"])))
        out.append("")
    have = [r for r in rows if r["ntc_int8"]]
    if have:
        out += ["## RTXNTC, every rate: level 0 dB with the INT8 weights (with the FP8 weights)", "",
                "| material | " + " | ".join("%g asked, %.2f bpp" % (p["rate"], p["bpp"]) for p in have[0]["ntc_int8"]) + " | runs |",
                "|" + "---|" * (2 + len(have[0]["ntc_int8"]))]
        for r in have:
            out.append("| %s | %s | %s |" % (r["asset"], " | ".join("%.2f (%.2f)" % (p["level"][0], q["level"][0]) for p, q in zip(r["ntc_int8"], r["ntc_fp8"])),
                                          "%s to %s" % (r["ntc_int8"][0]["runs"][0], r["ntc_int8"][-1]["runs"][0])))
        out.append("")
    out += ["What is not equal between the methods: codec A has " + SEED_TEXT + " and RTXNTC has one; RTXNTC's training is its default;",
            "the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run."]
    return out, {"order_of_stats": "min, max, median, mean", "materials": assets, "summary": summary, "rows": rows}


def main():
    if sys.argv[1:] == ["check"]:
        out, _ = build(CHECK_ASSETS, CHECK_NAMES, "CHECK of scripts/reserves_report.py on two development materials. Not a result of the test.")
        print("\n".join(out))
        return
    if sys.argv[1:] == ["hutong"]:
        # P26: six surfaces of the Unreal scene (experiments/p26_hutong.py). One seed, so run it with SEEDS=0.
        out, report = build(HUTONG_SURFACES, HUTONG_NAMES, "Six surfaces of the scene Hutong After Rain: codec A v2 and the headline "
                            "recipe, RTXNTC and ASTC -exhaustive, full mip chain, 2048", prefix="hts_")
        out[2:2] = ["Materials: the six surface materials of the Unreal scene that are not the brick wall (the wall is a development material). "
                    "They are mostly assets from online libraries, stored in the scene as 8K JPEG sources and scaled to 2048 "
                    "(`scripts/hutong_extract.py`); they are not in this repository. Codec A: %s. The recipes are the frozen ones, and no setting "
                    "was changed for these surfaces. The measure that was fixed before the first run is v2 against ASTC (the docstring of "
                    "`experiments/p26_hutong.py`); the line under \"The primary outcome\" below is the comparison with RTXNTC, which was added "
                    "with the same rules as in the reserve test. %s have no AO map: their AO is constant white, which is the easiest "
                    "channel a codec can get." % (SEED_TEXT, ", ".join(HUTONG_NO_AO)), ""]
        report["seeds"], report["no_ao_map"] = list(SEEDS), HUTONG_NO_AO
        open("results/figures/hutong_table.md", "w", newline="\n").write("\n".join(out) + "\n")
        json.dump(report, open("results/hutong_report.json", "w", newline="\n"), indent=1)
        print("\n".join(out[:40]))
        return
    if sys.argv[1:] == ["bench30"]:
        picks = json.load(open("textures/bench30/selection.json"))["picks"]
        out, report = build(picks, BENCH_NAMES, "codec A v2 on the 30 benchmark materials: v2 and the headline recipe, RTXNTC and ASTC -exhaustive, full mip chain, 2048")
        out[2:2] = ["Materials: the 30 picks of `textures/bench30/selection.json`. Codec A: %s. This is NOT a clean test: the benchmark results of the "
                    "headline recipe on these materials were known when v2 was designed. The settings of v2 were chosen on the eight development "
                    "materials only, and no setting was changed after the first v2 run on these materials. The clean test is "
                    "`results/figures/reserves_table.md`." % SEED_TEXT, ""]
        report["seeds"] = list(SEEDS)
        open("results/figures/bench30_v2_table.md", "w", newline="\n").write("\n".join(out) + "\n")
        json.dump(report, open("results/bench30_v2_report.json", "w", newline="\n"), indent=1)
        print("\n".join(out[:40]))
        return
    reserves = json.load(open("textures/bench30/selection.json"))["reserves"]
    rows = json.load(open("textures/bench30/reserves_download.json"))["reserves"]
    assert [r["asset"] for r in rows] == reserves, "textures/bench30/reserves_download.json does not list the reserves in order"
    assets = [r["asset"] for r in rows if r["status"] == "ok"]
    dropped = ["%s (%s)" % (r["asset"], r["reason"]) for r in rows if r["status"] != "ok"]
    out, report = build(assets, TEST_NAMES, "The test on the reserve materials: codec A v2 and the headline recipe, RTXNTC and ASTC -exhaustive, full mip chain, 2048")
    out[2:2] = ["Materials: the %d reserves of `textures/bench30/selection.json` that passed the download check, of %d reserves. Dropped: %s. "
                "No method compressed these materials before this test, and no setting was changed after the first run on them." % (
                    len(assets), len(reserves), ", ".join(dropped) or "none"), ""]
    report["dropped"] = dropped
    open("results/figures/reserves_table.md", "w", newline="\n").write("\n".join(out) + "\n")
    json.dump(report, open("results/reserves_report.json", "w", newline="\n"), indent=1)
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
