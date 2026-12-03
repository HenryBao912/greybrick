"""The 30-material benchmark (P17): codec A, ASTC -exhaustive and RTXNTC, from the records of experiments/p17_bench30.py.

Usage: scripts/bench30_report.py
Reads textures/bench30/selection.json (the picks and their ambientCG categories), results/runs.jsonl (codec A, names
p17_bench30_<id>_d2[_seed<N>]), results/bench30_astc_mixes.json (all 216 ASTC -exhaustive mixes per material) and
results/rtxntc_runs.jsonl (RTXNTC). All three are full mip chains at 2048, scored by ntc.metrics.evaluate against the
same reference chain. Chain bpp = all bits of all levels / texels of level 0. A material is in the table when it has
records of all three methods.

The rules are the ones of the first eight materials.
Codec A against ASTC, as scripts/headline_report.py, per seed, then the seed mean:
  equal chain memory  = ASTC's best mix whose mip-0 bpp is at most 0.75 x 1.01 x our chain bpp, the same blocks on every level
  equal quality       = ASTC's cheapest mix whose level-0 PSNR reaches ours; memory ratio = its chain bpp / our chain bpp
RTXNTC against ASTC, as scripts/rtxntc_report.py: the same two rules for every RTXNTC rate. The material table gives
  the 3.75 rate, which is the measured rate nearest to codec A's memory.
Codec A against RTXNTC, as scripts/rtxntc_report.py (its functions are imported), at codec A's chain bpp:
  interpolated        = RTXNTC's level PSNR at codec A's chain bpp, on a straight line between its two nearest runs
  equal quality       = the chain bpp at which that line reaches codec A's level-0 PSNR / codec A's chain bpp
  The winner is named from the interpolated level-0 difference; under 0.2 dB it is called level.
If no ASTC mix reaches a level-0 PSNR, the ratio is a lower bound from ASTC's largest mix (4x4 4x4 4x4) and is marked ">".
Writes results/figures/bench30_table.md and results/bench30_report.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rtxntc_report import LEVEL, bpp_reaching, interp  # noqa: E402

mean = lambda v: sum(v) / len(v)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
TILE_LIKE = ("Tiles", "Paving Stones", "Roofing Tiles")
# The selection file gives no category to a replacement pick. This is the displayCategory that ambientcg.com lists for it.
CATEGORY_OF_REPLACEMENT = {"Rust008": "Rust"}


def against_astc(mixes, bpp, level):
    """The two headline rules for one chain (its chain bpp and its PSNR on levels 0 to 5) against the ASTC mixes.
    Returns (ASTC level 0 at equal memory, gain, levels above, memory ratio, ratio is a lower bound)."""
    under = [m for m in mixes if m["bpp"] <= bpp * 1.01 * 0.75]
    reach = [m for m in mixes if m["psnr"][0] >= level[0]]
    eq = max(under, key=lambda m: m["psnr"][0]) if under else None
    enough = min(reach, key=lambda m: m["bpp"]) if reach else max(mixes, key=lambda m: m["bpp"])
    return (eq["psnr"][0] if eq else None, level[0] - eq["psnr"][0] if eq else None,
            sum(a > b for a, b in zip(level, eq["psnr"])) if eq else None, enough["chain_bpp"] / bpp, not reach)


def main():
    sel = json.load(open("textures/bench30/selection.json"))
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    by_name = {r["name"]: r for r in runs}     # the last record of a name
    all_mixes = json.load(open("results/bench30_astc_mixes.json")) if os.path.exists("results/bench30_astc_mixes.json") else {}
    ntc = [json.loads(line) for line in open("results/rtxntc_runs.jsonl") if line.strip()]
    ntc = [r for r in ntc if r["training_steps"] == 100000 and "genmips" not in r["name"]]   # the default recipe only
    rows, missing = [], []
    for asset in sel["picks"]:
        material, category = "acg_" + asset.lower(), sel["categories_of_picks"].get(asset, CATEGORY_OF_REPLACEMENT.get(asset, "?"))
        a_runs = [by_name[n] for n in ("p17_bench30_%s_d2%s" % (asset.lower(), "_seed%d" % s if s else "") for s in (0, 1, 2)) if n in by_name]
        mine = [r for r in ntc if r["material"] == material]
        if not a_runs or material not in all_mixes or not mine:
            missing.append(asset)
            continue
        mixes = all_mixes[material]
        # Codec A against ASTC, per seed.
        a_bpp = a_runs[0]["bpp"]
        a_level = [mean([r["mips"][k]["psnr_all"] for r in a_runs]) for k in range(6)]
        per_seed = [against_astc(mixes, r["bpp"], [m["psnr_all"] for m in r["mips"]]) for r in a_runs]
        # RTXNTC: one point per requested rate, the mean over its seeds.
        points = []
        for rate in sorted({r["requested_bpp"] for r in mine}):
            same = [r for r in mine if r["requested_bpp"] == rate]
            p = {"rate": rate, "bpp": mean([r["bpp"] for r in same]), "runs": [r["run_id"] for r in same],
                 "level": [mean([r["mips"][k]["psnr_all"] for r in same]) for k in range(6)]}
            p["astc0"], p["gain_e"], p["above_e"], p["ratio_e"], p["ratio_bound"] = against_astc(mixes, p["bpp"], p["level"])
            points.append(p)
        points.sort(key=lambda p: p["bpp"])
        near = min(points, key=lambda p: abs(p["rate"] - 3.75))
        # Codec A against RTXNTC at codec A's memory.
        fit = [p for p in points if p["bpp"] <= a_bpp * 1.01]
        best = max(fit, key=lambda p: p["level"][0]) if fit else None
        line = [interp(points, a_bpp, lambda p, k=k: p["level"][k]) for k in range(6)]
        need, note = bpp_reaching(points, a_level[0])
        diff = a_level[0] - line[0] if line[0] is not None else (a_level[0] - best["level"][0] if best else None)
        winner = "not covered" if diff is None else "level" if abs(diff) < LEVEL else "codec A" if diff > 0 else "RTXNTC"
        astc_at_a = a_level[0] - mean([s[1] for s in per_seed])
        rows.append({
            "asset": asset, "material": material, "category": category, "a_bpp": a_bpp, "a_runs": [r["run_id"] for r in a_runs],
            "a_seeds": [r["seed"] for r in a_runs], "a_level": a_level,
            "a_device": sorted({"%s, torch %s" % (r["device"], r["config"].get("env", {}).get("torch")) for r in a_runs}), "a_level0_per_seed": [r["psnr_all"] for r in a_runs],
            "a_seconds": [r["seconds"] for r in a_runs], "astc_level0_at_a": astc_at_a,
            "a_gain_e": mean([s[1] for s in per_seed]), "a_above_e": [s[2] for s in per_seed], "a_ratio_e": mean([s[3] for s in per_seed]),
            "a_ratio_e_per_seed": [s[3] for s in per_seed], "a_ratio_bound": any(s[4] for s in per_seed),
            "ntc_points": points, "ntc_near": near, "ntc_line": line,
            "ntc_gain_at_a": line[0] - astc_at_a if line[0] is not None else None,
            "diff": diff, "diff_measured": a_level[0] - best["level"][0] if best else None, "best": best,
            "a_above_line": sum(a > b for a, b in zip(a_level, line)) if line[0] is not None else None,
            "need_bpp": need, "need_note": note, "ratio_ntc": need / a_bpp, "winner": winner})
    if not rows:
        sys.exit("no material has records of all three methods yet")

    def summary(group):
        """Range and median lines, and the win counts, for a list of rows."""
        ga, ra = [r["a_gain_e"] for r in group], [r["a_ratio_e"] for r in group]
        gn, rn = [r["ntc_near"]["gain_e"] for r in group], [r["ntc_near"]["ratio_e"] for r in group]
        d, rr = [r["diff"] for r in group if r["diff"] is not None], [r["ratio_ntc"] for r in group]
        return {"n": len(group), "a_gain": [min(ga), max(ga), med(ga)], "a_ratio": [min(ra), max(ra), med(ra)],
                "a_wins_astc": sum(g > 0 for g in ga), "a_levels_above": sum(sum(r["a_above_e"]) for r in group),
                "a_levels_total": sum(6 * len(r["a_above_e"]) for r in group),
                "ntc_gain": [min(gn), max(gn), med(gn)], "ntc_ratio": [min(rn), max(rn), med(rn)], "ntc_wins_astc": sum(g > 0 for g in gn),
                "ntc_levels_above": sum(r["ntc_near"]["above_e"] for r in group), "ntc_levels_total": 6 * len(group),
                "diff": [min(d), max(d), med(d)] if d else None, "ratio_ntc": [min(rr), max(rr), med(rr)],
                "wins": {w: sum(r["winner"] == w for r in group) for w in ("codec A", "RTXNTC", "level", "not covered")}}

    total = summary(rows)
    cats = sorted({r["category"] for r in rows}, key=lambda c: (-sum(r["category"] == c for r in rows), c))
    by_cat = {c: summary([r for r in rows if r["category"] == c]) for c in cats}
    groups = {"Tiles, Paving Stones and Roofing Tiles together": [r for r in rows if r["category"] in TILE_LIKE],
              "all other categories together": [r for r in rows if r["category"] not in TILE_LIKE]}
    by_group = {k: summary(v) for k, v in groups.items() if v}
    first = [r for r in ntc if r["material"] == rows[0]["material"]][0]
    seeds = sorted({s for r in rows for s in r["a_seeds"]})
    dev = sorted({d for r in rows for d in r["a_device"]})
    f3 = lambda v, form: form % tuple(v)  # noqa: E731
    w = total["wins"]
    out = ["# The 30-material benchmark: codec A, ASTC -exhaustive and RTXNTC, full mip chain, 2048", "",
           "Materials: %d of the 30 picks of `textures/bench30/selection.json`, drawn by `scripts/select_materials.py` before any result%s." % (
               len(rows), "" if not missing else " (no complete records yet for: %s)" % ", ".join(missing)),
           "Codec A: the frozen headline recipe (one 64,64 decoder, 8 channels, 4-bit small grids, decay 2, 96,000 steps), %.2f chain bpp, seeds %s, trained on %s." % (
               rows[0]["a_bpp"], ", ".join(str(s) for s in seeds), "; ".join(dev)),
           "ASTC: astcenc 5.7.1 -exhaustive, all 216 block-size mixes of the three textures (`results/bench30_astc_mixes.json`).",
           "RTXNTC: %s, on %s, %d training steps, seed %s, six rates, our mip chain. Decode: %s." % (
               first["tool_version"], first["gpu"], first["training_steps"], ", ".join(str(s) for s in sorted({r["seed"] for r in ntc})), first["decode"]),
           "All three are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Chain bpp = all bits of all levels / texels of level 0.",
           "Rules: the docstring of `scripts/bench30_report.py`; they are the rules of `headline_table.md` and `rtxntc_table.md`.", "",
           "## Summary", "",
           "| | range | median | wins |", "|---|---|---|---|",
           "| Codec A against ASTC: level 0 at equal chain memory | %s | %+.2f dB | codec A above ASTC on %d of %d materials |" % (
               f3(total["a_gain"][:2], "%+.2f to %+.2f dB"), total["a_gain"][2], total["a_wins_astc"], total["n"]),
           "| Codec A against ASTC: ASTC memory for codec A's level-0 quality | %s | %.2fx | levels 0 to 5 above ASTC, all seeds: %d of %d |" % (
               f3(total["a_ratio"][:2], "%.2fx to %.2fx"), total["a_ratio"][2], total["a_levels_above"], total["a_levels_total"]),
           "| RTXNTC (3.75 rate, %.2f bpp) against ASTC: level 0 at equal chain memory | %s | %+.2f dB | RTXNTC above ASTC on %d of %d materials |" % (
               rows[0]["ntc_near"]["bpp"], f3(total["ntc_gain"][:2], "%+.2f to %+.2f dB"), total["ntc_gain"][2], total["ntc_wins_astc"], total["n"]),
           "| RTXNTC against ASTC: ASTC memory for RTXNTC's level-0 quality | %s | %.2fx | levels 0 to 5 above ASTC: %d of %d |" % (
               f3(total["ntc_ratio"][:2], "%.2fx to %.2fx"), total["ntc_ratio"][2], total["ntc_levels_above"], total["ntc_levels_total"]),
           "| Codec A minus RTXNTC, level 0 at codec A's memory | %s | %+.2f dB | codec A better on %d, RTXNTC better on %d, level (under %.1f dB) on %d%s |" % (
               f3(total["diff"][:2], "%+.2f to %+.2f dB"), total["diff"][2], w["codec A"], w["RTXNTC"], LEVEL, w["level"],
               ", not covered %d" % w["not covered"] if w["not covered"] else ""),
           "| RTXNTC memory for codec A's level-0 quality (above 1: RTXNTC needs more) | %s | %.2fx | |" % (
               f3(total["ratio_ntc"][:2], "%.2fx to %.2fx"), total["ratio_ntc"][2]), ""]
    if w["RTXNTC"] > w["codec A"]:
        verdict = "**Between the two neural codecs, RTXNTC wins this benchmark: it is better on %d of %d materials, codec A on %d.**" % (w["RTXNTC"], total["n"], w["codec A"])
    elif w["codec A"] > w["RTXNTC"]:
        verdict = "**Between the two neural codecs, codec A wins this benchmark: it is better on %d of %d materials, RTXNTC on %d.**" % (w["codec A"], total["n"], w["RTXNTC"])
    else:
        verdict = "**Between the two neural codecs there is no winner: each is better on %d of %d materials.**" % (w["codec A"], total["n"])
    out += [verdict + " The median of codec A minus RTXNTC is %+.2f dB." % total["diff"][2],
            "Against ASTC -exhaustive at equal chain memory, codec A is above on %d of %d materials and RTXNTC on %d of %d." % (
                total["a_wins_astc"], total["n"], total["ntc_wins_astc"], total["n"])]
    under = ["%s (%+.2f dB)" % (r["asset"], r["a_gain_e"]) for r in rows if r["a_gain_e"] is not None and r["a_gain_e"] <= 0]
    if under:
        out.append("ASTC is above codec A on: %s." % ", ".join(under))
    out += ["A memory ratio with > or with \"at most\" in the tables below is a bound; the ranges and medians here use the bound.", "",
            "## By ambientCG category", "",
            "| category | materials | codec A over ASTC, median dB | ASTC memory for codec A's quality, median | RTXNTC over ASTC, median dB | codec A minus RTXNTC, median dB (range) | better: codec A, RTXNTC, level |",
            "|" + "---|" * 7]
    for label, s in list(by_group.items()) + list(by_cat.items()):
        out.append("| %s | %d | %+.2f | %.2fx | %+.2f | %+.2f (%+.2f to %+.2f) | %d, %d, %d |" % (
            label, s["n"], s["a_gain"][2], s["a_ratio"][2], s["ntc_gain"][2], s["diff"][2], s["diff"][0], s["diff"][1],
            s["wins"]["codec A"], s["wins"]["RTXNTC"], s["wins"]["level"]))
    out += ["", "## Per material, at codec A's memory (%.2f chain bpp)" % rows[0]["a_bpp"], "",
            "| material | category | ASTC level 0 | RTXNTC level 0, interpolated | codec A level 0, seed mean (runs) | codec A over ASTC | ASTC memory for codec A's quality | levels 0 to 5 above ASTC, per seed | codec A minus RTXNTC | the same against the best measured RTXNTC run at or under this memory | levels where codec A is above RTXNTC | RTXNTC memory for codec A's quality | better of the two neural codecs |",
            "|" + "---|" * 13]
    for r in rows:
        measured = "no run at or under" if r["best"] is None else "%+.2f (%.2f dB at %.2f bpp)" % (r["diff_measured"], r["best"]["level"][0], r["best"]["bpp"])
        ratio = {"": "%.2fx (%.2f bpp)", "under": "at most %.2fx (reached at %.2f bpp, the lowest rate run)",
                 "over": "over %.2fx (not reached at %.2f bpp, the highest rate run)"}[r["need_note"]] % (r["ratio_ntc"], r["need_bpp"])
        out.append("| %s | %s | %.2f | %s | %.2f (%s) | %+.2f | %s%.2fx | %s | %s | %s | %s | %s | %s |" % (
            r["asset"], r["category"], r["astc_level0_at_a"], "no run" if r["ntc_line"][0] is None else "%.2f" % r["ntc_line"][0],
            r["a_level"][0], ", ".join(r["a_runs"]), r["a_gain_e"], ">" if r["a_ratio_bound"] else "", r["a_ratio_e"],
            ", ".join(str(v) for v in r["a_above_e"]), "no run" if r["diff"] is None else "%+.2f" % r["diff"], measured,
            "no run" if r["a_above_line"] is None else "%d of 6" % r["a_above_line"], ratio, r["winner"]))
    out += ["", "## RTXNTC against ASTC -exhaustive, the 3.75 rate", "",
            "| material | chain bpp | RTXNTC level 0 dB (run) | level 0 over ASTC at equal chain memory | ASTC memory for RTXNTC's level-0 quality | levels 0 to 5 above ASTC |",
            "|" + "---|" * 6]
    for r in rows:
        p = r["ntc_near"]
        out.append("| %s | %.2f | %.2f (%s) | %+.2f | %s%.2fx | %d |" % (
            r["asset"], p["bpp"], p["level"][0], ", ".join(p["runs"]), p["gain_e"], ">" if p["ratio_bound"] else "", p["ratio_e"], p["above_e"]))
    out += ["", "## RTXNTC, every rate: level 0 dB (over ASTC at equal chain memory)", "",
            "| material | " + " | ".join("%g asked, %.2f bpp" % (p["rate"], p["bpp"]) for p in rows[0]["ntc_points"]) + " |",
            "|" + "---|" * (1 + len(rows[0]["ntc_points"]))]
    for r in rows:
        out.append("| %s | %s |" % (r["asset"], " | ".join(
            "%.2f (%s)" % (p["level"][0], "no ASTC mix this small" if p["gain_e"] is None else "%+.2f" % p["gain_e"]) for p in r["ntc_points"])))
    out += ["", "What is not equal between the methods: codec A has three seeds and RTXNTC has one; RTXNTC groups mip levels and samples",
            "them in training in its own way, and its training length is its default; codec A's recipe was tuned on the hutong wall",
            "and was not changed for these materials. The interpolated column is a straight line between two measured rates, not a run.",
            "The category of Rust008, the one replacement pick, is not in the selection file; it is the category that ambientcg.com lists.",
            "Largest seed spread of codec A's level 0 on these materials: %.2f dB." % max(max(r["a_level0_per_seed"]) - min(r["a_level0_per_seed"]) for r in rows)]
    open("results/figures/bench30_table.md", "w", newline="\n").write("\n".join(out) + "\n")
    json.dump({"summary": total, "by_category": by_cat, "by_group": by_group, "rows": rows, "missing": missing},
              open("results/bench30_report.json", "w", newline="\n"), indent=1)
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
