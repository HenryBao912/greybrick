"""The 30-material benchmark (P17): codec A, ASTC -exhaustive and RTXNTC, from the records of experiments/p17_bench30.py.

Usage: scripts/bench30_report.py
Reads
  textures/bench30/selection.json    the picks and their ambientCG categories
  results/runs.jsonl                 codec A, names p17_bench30_<id>_d2[_seed<N>]
  results/astc_layout_runs.jsonl     ASTC -exhaustive, the nine textures of the five layouts of P18 (experiments/p18_astc_layouts.py).
                                     All 540 mixes of a material are computed here with mixes_of of scripts/astc_layouts_report.py.
  results/bench30_astc_mixes.json    ASTC -exhaustive, the 216 mixes of the three-texture layout (color, normal, AO+roughness),
                                     encoded by experiments/p17_bench30.py. The first version of this table used only these.
  results/rtxntc_runs.jsonl          RTXNTC, the first runs. The scored decode uses the FP8 weights.
  results/rtxntc_int8_runs.jsonl     RTXNTC, the same runs made again; each file scored with the FP8 and with the INT8 weights.
All are full mip chains at 2048, scored by ntc.metrics.evaluate against the same reference chain. Chain bpp = all bits of
all levels / texels of level 0. A material is in the table when it has records of all of these.

The rules are the ones of the first eight materials.
Against ASTC, as scripts/headline_report.py (codec A per seed, then the seed mean; RTXNTC per rate):
  equal chain memory  = ASTC's best mix whose mip-0 bpp is at most 0.75 x 1.01 x the chain bpp, the same blocks on every level
  equal quality       = ASTC's cheapest mix whose level-0 PSNR reaches the codec's; memory ratio = its chain bpp / the codec's
  "best layout" takes the mix from all 540 mixes of the five layouts; "three textures" takes it from the 216 mixes of the
  one layout. As in scripts/headline_report.py, the cheapest mix is the one of the smallest chain bpp for the best layout
  and of the smallest mip-0 bpp for the three textures.
  If no ASTC mix reaches a level-0 PSNR, the ratio is a lower bound from ASTC's largest mix (4x4 4x4 4x4) and is marked ">".
Codec A against RTXNTC, as scripts/rtxntc_report.py (its functions are imported), at codec A's chain bpp:
  interpolated        = RTXNTC's level PSNR at codec A's chain bpp, on a straight line between its two nearest runs
  equal quality       = the chain bpp at which that line reaches codec A's level-0 PSNR / codec A's chain bpp
  The winner is named from the interpolated level-0 difference; under 0.2 dB it is called level.
  This comparison is made three times: with the first RTXNTC runs (FP8 weights), with the FP8 score of the new runs, and
  with the INT8 score of the new runs. The two scores of a new run are of the same .ntc file.
Each summary line gives the range, the median and the mean.
Writes results/figures/bench30_table.md and results/bench30_report.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astc_layouts_report import FIRST, mixes_of  # noqa: E402
from rtxntc_report import LEVEL, bpp_reaching, interp  # noqa: E402

mean = lambda v: sum(v) / len(v)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
stats = lambda v: [min(v), max(v), med(v), mean(v)] if v else None  # noqa: E731
TILE_LIKE = ("Tiles", "Paving Stones", "Roofing Tiles")
# The selection file gives no category to a replacement pick. This is the displayCategory that ambientcg.com lists for it.
CATEGORY_OF_REPLACEMENT = {"Rust008": "Rust"}
BEST, THREE = "best", "three"   # the two sets of ASTC mixes: all five layouts, and the three-texture layout only
CHEAPEST_BY = {BEST: "chain_bpp", THREE: "bpp"}


def against_astc(mixes, bpp, level, cheapest_by="bpp"):
    """The two headline rules for one chain (its chain bpp and its PSNR on levels 0 to 5) against a set of ASTC mixes.
    Returns (ASTC level 0 at equal memory, gain, levels above, memory ratio, ratio is a lower bound, layout of the equal-memory mix)."""
    under = [m for m in mixes if m["bpp"] <= bpp * 1.01 * 0.75]
    reach = [m for m in mixes if m["psnr"][0] >= level[0]]
    eq = max(under, key=lambda m: m["psnr"][0]) if under else None
    enough = min(reach, key=lambda m: m[cheapest_by]) if reach else max(mixes, key=lambda m: m["bpp"])
    return (eq["psnr"][0] if eq else None, level[0] - eq["psnr"][0] if eq else None,
            sum(a > b for a, b in zip(level, eq["psnr"])) if eq else None, enough["chain_bpp"] / bpp, not reach,
            "%s: %s" % (eq.get("layout", FIRST), " ".join(eq["mix"])) if eq else None)


def astc_fields(sets, bpp, level):
    """against_astc for both sets of mixes, as one dictionary."""
    out = {}
    for which, mixes in sets.items():
        v = against_astc(mixes, bpp, level, CHEAPEST_BY[which])
        out[which] = {"astc0": v[0], "gain": v[1], "above": v[2], "ratio": v[3], "bound": v[4], "mix": v[5]}
    return out


def rate_points(records, sets, levels_of):
    """One point per requested rate, the mean over its seeds, each against both sets of ASTC mixes."""
    points = []
    for rate in sorted({r["requested_bpp"] for r in records}):
        same = [r for r in records if r["requested_bpp"] == rate]
        p = {"rate": rate, "bpp": mean([r["bpp"] for r in same]), "runs": [r["run_id"] for r in same],
             "level": [mean([levels_of(r)[k]["psnr_all"] for r in same]) for k in range(6)]}
        p["astc"] = astc_fields(sets, p["bpp"], p["level"])
        points.append(p)
    return sorted(points, key=lambda p: p["bpp"])


def versus(points, a_bpp, a_level):
    """Codec A against the RTXNTC points at codec A's memory: the rules of scripts/rtxntc_report.py."""
    fit = [p for p in points if p["bpp"] <= a_bpp * 1.01]
    best = max(fit, key=lambda p: p["level"][0]) if fit else None
    line = [interp(points, a_bpp, lambda p, k=k: p["level"][k]) for k in range(6)]
    need, note = bpp_reaching(points, a_level[0])
    diff = a_level[0] - line[0] if line[0] is not None else (a_level[0] - best["level"][0] if best else None)
    winner = "not covered" if diff is None else "level" if abs(diff) < LEVEL else "codec A" if diff > 0 else "RTXNTC"
    return {"line": line, "diff": diff, "best": best, "diff_measured": a_level[0] - best["level"][0] if best else None,
            "a_above_line": sum(a > b for a, b in zip(a_level, line)) if line[0] is not None else None,
            "need_bpp": need, "need_note": note, "ratio": need / a_bpp, "winner": winner}


def main():
    sel = json.load(open("textures/bench30/selection.json"))
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    by_name = {r["name"]: r for r in runs}     # the last record of a name
    three_mixes = json.load(open("results/bench30_astc_mixes.json"))
    layout_records = {(r["material"], r["texture"], r["block"]): r for r in map(json.loads, open("results/astc_layout_runs.jsonl"))}
    default = lambda r: r["training_steps"] == 100000 and "genmips" not in r["name"]  # noqa: E731  the default recipe only
    ntc = [r for r in (json.loads(line) for line in open("results/rtxntc_runs.jsonl") if line.strip()) if default(r)]
    new = [r for r in (json.loads(line) for line in open("results/rtxntc_int8_runs.jsonl") if line.strip()) if default(r)]
    rows, missing, layout_check, repeat = [], [], 0.0, []
    for asset in sel["picks"]:
        material, category = "acg_" + asset.lower(), sel["categories_of_picks"].get(asset, CATEGORY_OF_REPLACEMENT.get(asset, "?"))
        a_runs = [by_name[n] for n in ("p17_bench30_%s_d2%s" % (asset.lower(), "_seed%d" % s if s else "") for s in (0, 1, 2)) if n in by_name]
        mine, again = [r for r in ntc if r["material"] == material], [r for r in new if r["material"] == material]
        all_mixes = mixes_of(layout_records, material)
        if not a_runs or material not in three_mixes or not all_mixes or not mine or not again:
            missing.append(asset)
            continue
        sets = {BEST: all_mixes, THREE: three_mixes[material]}
        # The three-texture layout was encoded two times (experiments/p17_bench30.py and experiments/p18_astc_layouts.py).
        theirs = {tuple(m["mix"]): m for m in all_mixes if m["layout"] == FIRST}
        for m in three_mixes[material]:
            assert m["bpp"] == theirs[tuple(m["mix"])]["bpp"]
            layout_check = max(layout_check, max(abs(a - b) for a, b in zip(m["psnr"], theirs[tuple(m["mix"])]["psnr"])))
        # Codec A against ASTC, per seed.
        a_bpp = a_runs[0]["bpp"]
        a_level = [mean([r["mips"][k]["psnr_all"] for r in a_runs]) for k in range(6)]
        per_seed = [astc_fields(sets, r["bpp"], [m["psnr_all"] for m in r["mips"]]) for r in a_runs]
        a_astc = {w: {"gain": mean([s[w]["gain"] for s in per_seed]), "above": [s[w]["above"] for s in per_seed],
                      "ratio": mean([s[w]["ratio"] for s in per_seed]), "ratio_per_seed": [s[w]["ratio"] for s in per_seed],
                      "bound": any(s[w]["bound"] for s in per_seed), "mix": sorted({s[w]["mix"] for s in per_seed})} for w in sets}
        for w in sets:
            a_astc[w]["astc0"] = a_level[0] - a_astc[w]["gain"]
        # RTXNTC: the first runs (FP8), and the new runs with both scores of each file.
        points = rate_points(mine, sets, lambda r: r["mips"])
        points_fp8 = rate_points(again, sets, lambda r: r["mips"])
        points_int8 = rate_points(again, sets, lambda r: r["int8"]["mips"])
        old = {r["name"]: r for r in mine}
        repeat += [r["psnr_all"] - old[r["name"]]["psnr_all"] for r in again if r["name"] in old]
        near = lambda pts: min(pts, key=lambda p: abs(p["rate"] - 3.75))  # noqa: E731
        vs = {"first": versus(points, a_bpp, a_level), "fp8": versus(points_fp8, a_bpp, a_level), "int8": versus(points_int8, a_bpp, a_level)}
        rows.append({
            "asset": asset, "material": material, "category": category, "a_bpp": a_bpp, "a_runs": [r["run_id"] for r in a_runs],
            "a_seeds": [r["seed"] for r in a_runs], "a_level": a_level,
            "a_device": sorted({"%s, torch %s" % (r["device"], r["config"].get("env", {}).get("torch")) for r in a_runs}),
            "a_level0_per_seed": [r["psnr_all"] for r in a_runs], "a_seconds": [r["seconds"] for r in a_runs], "a_astc": a_astc,
            "ntc_points": points, "ntc_points_new_fp8": points_fp8, "ntc_points_new_int8": points_int8,
            "ntc_near": near(points), "ntc_near_int8": near(points_int8), "vs": vs,
            "int8_minus_fp8": [b["level"][0] - a["level"][0] for a, b in zip(points_fp8, points_int8)]})
    if not rows:
        sys.exit("no material has records of all the methods yet")

    def summary(group):
        """Range, median and mean (in that order: min, max, median, mean), and the win counts, for a list of rows."""
        s = {"n": len(group)}
        for w in (BEST, THREE):
            ga, gn = [r["a_astc"][w]["gain"] for r in group], [r["ntc_near"]["astc"][w]["gain"] for r in group]
            g8 = [r["ntc_near_int8"]["astc"][w]["gain"] for r in group]
            s[w] = {"a_gain": stats(ga), "a_ratio": stats([r["a_astc"][w]["ratio"] for r in group]), "a_wins_astc": sum(g > 0 for g in ga),
                    "a_levels_above": sum(sum(r["a_astc"][w]["above"]) for r in group), "a_levels_total": sum(6 * len(r["a_astc"][w]["above"]) for r in group),
                    "ntc_gain": stats(gn), "ntc_ratio": stats([r["ntc_near"]["astc"][w]["ratio"] for r in group]), "ntc_wins_astc": sum(g > 0 for g in gn),
                    "ntc_levels_above": sum(r["ntc_near"]["astc"][w]["above"] for r in group), "ntc_levels_total": 6 * len(group),
                    "ntc_int8_gain": stats(g8), "ntc_int8_ratio": stats([r["ntc_near_int8"]["astc"][w]["ratio"] for r in group]),
                    "ntc_int8_wins_astc": sum(g > 0 for g in g8)}
        for which in ("first", "fp8", "int8"):
            d = [r["vs"][which]["diff"] for r in group if r["vs"][which]["diff"] is not None]
            s[which] = {"diff": stats(d), "ratio": stats([r["vs"][which]["ratio"] for r in group]),
                        "wins": {w: sum(r["vs"][which]["winner"] == w for r in group) for w in ("codec A", "RTXNTC", "level", "not covered")}}
        return s

    total = summary(rows)
    cats = sorted({r["category"] for r in rows}, key=lambda c: (-sum(r["category"] == c for r in rows), c))
    by_cat = {c: summary([r for r in rows if r["category"] == c]) for c in cats}
    groups = {"Tiles, Paving Stones and Roofing Tiles together": [r for r in rows if r["category"] in TILE_LIKE],
              "all other categories together": [r for r in rows if r["category"] not in TILE_LIKE]}
    by_group = {k: summary(v) for k, v in groups.items() if v}
    first = [r for r in ntc if r["material"] == rows[0]["material"]][0]
    seeds = sorted({s for r in rows for s in r["a_seeds"]})
    dev = sorted({d for r in rows for d in r["a_device"]})
    gap = [g for r in rows for g in r["int8_minus_fp8"]]
    n = total["n"]
    db = lambda v: "%+.2f to %+.2f dB | %+.2f dB | %+.2f dB" % tuple(v)  # noqa: E731
    xx = lambda v: "%.2fx to %.2fx | %.2fx | %.2fx" % tuple(v)  # noqa: E731
    wins = lambda w: "codec A better on %d, RTXNTC better on %d, level (under %.1f dB) on %d%s" % (  # noqa: E731
        w["codec A"], w["RTXNTC"], LEVEL, w["level"], ", not covered %d" % w["not covered"] if w["not covered"] else "")
    name = {BEST: "best of five layouts", THREE: "three textures only"}
    out = ["# The 30-material benchmark: codec A, ASTC -exhaustive and RTXNTC, full mip chain, 2048", "",
           "Materials: %d of the 30 picks of `textures/bench30/selection.json`, drawn by `scripts/select_materials.py` before any result%s." % (
               len(rows), "" if not missing else " (no complete records yet for: %s)" % ", ".join(missing)),
           "Codec A: the frozen headline recipe (one 64,64 decoder, 8 channels, 4-bit small grids, decay 2, 96,000 steps), %.2f chain bpp, seeds %s, trained on %s." % (
               rows[0]["a_bpp"], ", ".join(str(s) for s in seeds), "; ".join(dev)),
           "ASTC: astcenc 5.7.1 -exhaustive. \"Best of five layouts\" is the best of all 540 block-size mixes of the five texture layouts of P18 "
           "(`results/astc_layout_runs.jsonl`). \"Three textures only\" is the best of the 216 mixes of one layout, color + normal + (AO, roughness) "
           "(`results/bench30_astc_mixes.json`); the first version of this table had only that layout. The two files hold separate encodes of "
           "that layout, on two computers: the largest difference of a level PSNR is %.4f dB." % layout_check,
           "RTXNTC: %s, on %s, %d training steps, seed %s, six rates, our mip chain. Decode: %s." % (
               first["tool_version"], first["gpu"], first["training_steps"], ", ".join(str(s) for s in sorted({r["seed"] for r in ntc})), first["decode"]),
           "RTXNTC weights: a .ntc file holds two sets of network weights, FP8 and INT8. The decode of the first runs (`results/rtxntc_runs.jsonl`) "
           "uses the FP8 set. The runs were made again (`results/rtxntc_int8_runs.jsonl`) and each new file was scored two times through the same "
           "Vulkan path: with the FP8 set and with the INT8 set (`--no-coopVec`). Both are scored decodes, not estimates.",
           "All methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Chain bpp = all bits of all levels / texels of level 0.",
           "Rules: the docstring of `scripts/bench30_report.py`; they are the rules of `headline_table.md` and `rtxntc_table.md`.", "",
           "## Summary", "",
           "| | range | median | mean | wins |", "|---|---|---|---|---|"]
    for w in (BEST, THREE):
        t = total[w]
        out += ["| Codec A against ASTC, %s: level 0 at equal chain memory | %s | codec A above ASTC on %d of %d materials |" % (
                    name[w], db(t["a_gain"]), t["a_wins_astc"], n),
                "| Codec A against ASTC, %s: ASTC memory for codec A's level-0 quality | %s | levels 0 to 5 above ASTC, all seeds: %d of %d |" % (
                    name[w], xx(t["a_ratio"]), t["a_levels_above"], t["a_levels_total"])]
    for w in (BEST, THREE):
        t = total[w]
        out += ["| RTXNTC (FP8, first runs, 3.75 rate, %.2f bpp) against ASTC, %s: level 0 at equal chain memory | %s | RTXNTC above ASTC on %d of %d materials |" % (
                    rows[0]["ntc_near"]["bpp"], name[w], db(t["ntc_gain"]), t["ntc_wins_astc"], n),
                "| RTXNTC (FP8, first runs) against ASTC, %s: ASTC memory for RTXNTC's level-0 quality | %s | levels 0 to 5 above ASTC: %d of %d |" % (
                    name[w], xx(t["ntc_ratio"]), t["ntc_levels_above"], t["ntc_levels_total"])]
    t = total[BEST]
    out += ["| RTXNTC (INT8, new runs, 3.75 rate) against ASTC, %s: level 0 at equal chain memory | %s | RTXNTC above ASTC on %d of %d materials |" % (
                name[BEST], db(t["ntc_int8_gain"]), t["ntc_int8_wins_astc"], n),
            "| RTXNTC (INT8, new runs) against ASTC, %s: ASTC memory for RTXNTC's level-0 quality | %s | |" % (name[BEST], xx(t["ntc_int8_ratio"]))]
    label = {"first": "first comparison: the first RTXNTC runs, FP8 weights", "fp8": "second comparison: the new RTXNTC runs, FP8 weights",
             "int8": "second comparison: the new RTXNTC runs, INT8 weights"}
    for which in ("first", "fp8", "int8"):
        out.append("| Codec A minus RTXNTC, level 0 at codec A's memory, %s | %s | %s |" % (label[which], db(total[which]["diff"]), wins(total[which]["wins"])))
    for which in ("first", "fp8", "int8"):
        out.append("| RTXNTC memory for codec A's level-0 quality (above 1: RTXNTC needs more), %s | %s | |" % (label[which], xx(total[which]["ratio"])))
    out.append("")

    def verdict(which, text):
        w = total[which]["wins"]
        if w["RTXNTC"] > w["codec A"]:
            head = "RTXNTC wins: it is better on %d of %d materials, codec A on %d, level on %d" % (w["RTXNTC"], n, w["codec A"], w["level"])
        elif w["codec A"] > w["RTXNTC"]:
            head = "codec A wins: it is better on %d of %d materials, RTXNTC on %d, level on %d" % (w["codec A"], n, w["RTXNTC"], w["level"])
        else:
            head = "there is no winner: each is better on %d of %d materials" % (w["codec A"], n)
        return "**Between the two neural codecs, %s, %s.** Codec A minus RTXNTC: median %+.2f dB, mean %+.2f dB." % (
            text, head, total[which]["diff"][2], total[which]["diff"][3])

    out += [verdict("first", "with the FP8 weights of RTXNTC (the first runs)"),
            verdict("int8", "with the INT8 weights of RTXNTC (the new runs)"),
            "INT8 minus FP8 at level 0, the same file, %d new runs: %+.2f to %+.2f dB, median %+.2f dB, mean %+.2f dB. INT8 is the lower one on %d runs." % (
                len(gap), min(gap), max(gap), med(gap), mean(gap), sum(g < 0 for g in gap)),
            "Repeat check: the FP8 level 0 of a new run minus the first run of the same name, %d runs: median %+.3f dB, mean %+.3f dB, largest difference %.2f dB. "
            "Training is not exactly repeatable." % (len(repeat), med(repeat), mean(repeat), max(abs(v) for v in repeat)),
            "Against ASTC -exhaustive (best of five layouts) at equal chain memory, codec A is above on %d of %d materials and RTXNTC on %d of %d." % (
                total[BEST]["a_wins_astc"], n, total[BEST]["ntc_wins_astc"], n)]
    for w in (BEST, THREE):
        under = ["%s (%+.2f dB)" % (r["asset"], r["a_astc"][w]["gain"]) for r in rows if r["a_astc"][w]["gain"] <= 0]
        out.append("ASTC (%s) is above codec A on: %s." % (name[w], ", ".join(under) if under else "no material"))
    out += ["A memory ratio with > or with \"at most\" in the tables below is a bound; the ranges, medians and means here use the bound.", "",
            "## By ambientCG category", "",
            "ASTC is the best of five layouts. Each cell with two numbers is median (mean).", "",
            "| category | materials | codec A over ASTC, dB | ASTC memory for codec A's quality | RTXNTC (FP8, first runs) over ASTC, dB | codec A minus RTXNTC, FP8 first runs, dB | its range | better: codec A, RTXNTC, level | codec A minus RTXNTC, INT8 new runs, dB | better: codec A, RTXNTC, level |",
            "|" + "---|" * 10]
    for lab, s in list(by_group.items()) + list(by_cat.items()):
        b, f, i = s[BEST], s["first"], s["int8"]
        out.append("| %s | %d | %+.2f (%+.2f) | %.2fx (%.2fx) | %+.2f (%+.2f) | %+.2f (%+.2f) | %+.2f to %+.2f | %d, %d, %d | %+.2f (%+.2f) | %d, %d, %d |" % (
            lab, s["n"], b["a_gain"][2], b["a_gain"][3], b["a_ratio"][2], b["a_ratio"][3], b["ntc_gain"][2], b["ntc_gain"][3],
            f["diff"][2], f["diff"][3], f["diff"][0], f["diff"][1], f["wins"]["codec A"], f["wins"]["RTXNTC"], f["wins"]["level"],
            i["diff"][2], i["diff"][3], i["wins"]["codec A"], i["wins"]["RTXNTC"], i["wins"]["level"]))
    out += ["", "## Per material: codec A (%.2f chain bpp) against ASTC -exhaustive" % rows[0]["a_bpp"], "",
            "| material | category | codec A level 0, seed mean (runs) | ASTC level 0 at equal chain memory, best of five layouts | that ASTC mix | codec A over ASTC, best of five layouts | the same, three textures only | ASTC memory for codec A's quality, best of five layouts | the same, three textures only | levels 0 to 5 above ASTC (best of five layouts), per seed |",
            "|" + "---|" * 10]
    ratio = lambda a: "%s%.2fx" % (">" if a["bound"] else "", a["ratio"])  # noqa: E731
    for r in rows:
        b, t = r["a_astc"][BEST], r["a_astc"][THREE]
        out.append("| %s | %s | %.2f (%s) | %.2f | %s | %+.2f | %+.2f | %s | %s | %s |" % (
            r["asset"], r["category"], r["a_level"][0], ", ".join(r["a_runs"]), b["astc0"], "; ".join(b["mix"]), b["gain"], t["gain"],
            ratio(b), ratio(t), ", ".join(str(v) for v in b["above"])))
    out += ["", "## Per material: codec A against RTXNTC, at codec A's memory (%.2f chain bpp)" % rows[0]["a_bpp"], "",
            "RTXNTC level 0 is interpolated between its two nearest rates. \"First\" = the first runs, FP8 weights. \"New FP8\" and \"new INT8\" = the two scores of the new runs.", "",
            "| material | codec A level 0 | RTXNTC level 0: first | new FP8 | new INT8 | codec A minus RTXNTC: first | new FP8 | new INT8 | first, against the best measured run at or under this memory | levels where codec A is above RTXNTC: first | new INT8 | RTXNTC memory for codec A's quality: first | new INT8 | better: first | better: new INT8 |",
            "|" + "---|" * 15]
    f2 = lambda v, form="%.2f": "no run" if v is None else form % v  # noqa: E731

    def need(v):
        return {"": "%.2fx (%.2f bpp)", "under": "at most %.2fx (reached at %.2f bpp, the lowest rate run)",
                "over": "over %.2fx (not reached at %.2f bpp, the highest rate run)"}[v["need_note"]] % (v["ratio"], v["need_bpp"])

    for r in rows:
        a, b, c = r["vs"]["first"], r["vs"]["fp8"], r["vs"]["int8"]
        measured = "no run at or under" if a["best"] is None else "%+.2f (%.2f dB at %.2f bpp)" % (a["diff_measured"], a["best"]["level"][0], a["best"]["bpp"])
        out.append("| %s | %.2f | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["asset"], r["a_level"][0], f2(a["line"][0]), f2(b["line"][0]), f2(c["line"][0]), f2(a["diff"], "%+.2f"), f2(b["diff"], "%+.2f"),
            f2(c["diff"], "%+.2f"), measured, f2(a["a_above_line"], "%d of 6"), f2(c["a_above_line"], "%d of 6"), need(a), need(c),
            a["winner"], c["winner"]))
    out += ["", "## RTXNTC against ASTC -exhaustive, the 3.75 rate", "",
            "| material | chain bpp | RTXNTC level 0 dB, FP8 (first run) | over ASTC at equal chain memory, best of five layouts | the same, three textures only | ASTC memory for RTXNTC's level-0 quality, best of five layouts | the same, three textures only | levels 0 to 5 above ASTC (best of five layouts) | RTXNTC level 0 dB, INT8 (new run) | over ASTC, best of five layouts | ASTC memory, best of five layouts |",
            "|" + "---|" * 11]
    for r in rows:
        p, q = r["ntc_near"], r["ntc_near_int8"]
        b, t, i = p["astc"][BEST], p["astc"][THREE], q["astc"][BEST]
        out.append("| %s | %.2f | %.2f (%s) | %+.2f | %+.2f | %s | %s | %d | %.2f (%s) | %+.2f | %s |" % (
            r["asset"], p["bpp"], p["level"][0], ", ".join(p["runs"]), b["gain"], t["gain"], ratio(b), ratio(t), b["above"],
            q["level"][0], ", ".join(q["runs"]), i["gain"], ratio(i)))
    out += ["", "## RTXNTC (FP8, first runs), every rate: level 0 dB (over ASTC at equal chain memory, best of five layouts)", "",
            "| material | " + " | ".join("%g asked, %.2f bpp" % (p["rate"], p["bpp"]) for p in rows[0]["ntc_points"]) + " |",
            "|" + "---|" * (1 + len(rows[0]["ntc_points"]))]
    for r in rows:
        out.append("| %s | %s |" % (r["asset"], " | ".join(
            "%.2f (%s)" % (p["level"][0], "no ASTC mix this small" if p["astc"][BEST]["gain"] is None else "%+.2f" % p["astc"][BEST]["gain"])
            for p in r["ntc_points"])))
    out += ["", "What is not equal between the methods: codec A has three seeds and RTXNTC has one; RTXNTC groups mip levels and samples",
            "them in training in its own way, and its training length is its default; codec A's recipe was tuned on the hutong wall",
            "and was not changed for these materials. The interpolated column is a straight line between two measured rates, not a run.",
            "The category of Rust008, the one replacement pick, is not in the selection file; it is the category that ambientcg.com lists.",
            "Largest seed spread of codec A's level 0 on these materials: %.2f dB." % max(max(r["a_level0_per_seed"]) - min(r["a_level0_per_seed"]) for r in rows)]
    open("results/figures/bench30_table.md", "w", newline="\n").write("\n".join(out) + "\n")
    json.dump({"order_of_stats": "min, max, median, mean", "summary": total, "by_category": by_cat, "by_group": by_group, "rows": rows,
               "missing": missing, "three_texture_layout_largest_difference_db": layout_check,
               "repeat_check_fp8_new_minus_first": {"n": len(repeat), "median": med(repeat), "mean": mean(repeat), "largest": max(abs(v) for v in repeat)},
               "int8_minus_fp8_level0": {"n": len(gap), "stats": stats(gap), "int8_lower_on": sum(g < 0 for g in gap)}},
              open("results/bench30_report.json", "w", newline="\n"), indent=1)
    print("\n".join(out[:46]))


if __name__ == "__main__":
    main()
