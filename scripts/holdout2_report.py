"""The clean test of P29 on the second held-out set: RULE 2 and RULE 2B of experiments/p29_v3.py.

Usage: scripts/holdout2_report.py         the report. It runs one time, after every record of the test is in the repo.
                                          If one record is missing, it prints only which records are missing (no value)
                                          and writes nothing.
       scripts/holdout2_report.py test    the same code on the 30 benchmark materials of P21, with stand-ins: "v3" =
                                          the v2 runs p21_<id>_v2 (three seeds), "v3s" = the headline runs
                                          p17_bench30_<id>_d2 (three seeds), "v2" = p21_<id>_v2 seed 0 only. Printed only.
                                          It is a test of this script, not a result. It reads no record of the second
                                          held-out set.
This script was written and committed before the first run of codec A on the second held-out set, from the text of the
rules only. No record of the test was read to write it.

Reads
  textures/holdout2/selection.json     the 30 picks
  results/runs*.jsonl                  codec A: p29_<id>_v3[_seed<N>] (arm A), p29_<id>_v3s[_seed<N>] (arm B), p29_<id>_v2
  results/astc_layout_runs.jsonl       ASTC -exhaustive, five layouts (P28)
  results/rtxntc_int8_runs.jsonl       RTXNTC, six rates, INT8 and FP8 weights (P28)
The rules of each comparison are those of scripts/reserves_report.py (its functions are imported): a codec value of a
material is the mean of its seeds; against RTXNTC, the RTXNTC value at the codec's chain bpp on a straight line between
its two nearest rates, "level" = under 0.2 dB; against ASTC, the best of the 540 mixes of five layouts.

The outcomes, as RULE 2 and RULE 2B fix them:
  1. Primary: v3 minus RTXNTC (INT8) at level 0, at v3's chain memory, mean of three seeds per material. Over the 30:
     median, mean, and the count above, below and level. The word: win = median and mean both above +0.2 dB and more
     materials above than below; level = median between -0.2 and +0.2 dB; loss = median below -0.2 dB; else mixed.
  2. Second: the same difference at mip level 4: median, mean, and the count above, below and level (0.2 dB band).
  3. Also: levels 0 to 5 above RTXNTC (of 180); v3 against ASTC at equal memory and the ASTC memory for v3's quality;
     v3 minus v2 by level. v2 has seed 0 only, so this is v3 (mean of three seeds) minus v2 (seed 0).
  4. Arm B: v3s minus v3 at level 0 (median, mean, range), and v3s minus RTXNTC (INT8) at level 0 at v3s's chain
     memory, with the same words.
  Also given: v2 minus RTXNTC (INT8) at level 0 with seed 0, as a third test of v2 on new materials.
Writes results/figures/holdout2_table.md and results/holdout2_report.json.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astc_layouts_report import mixes_of  # noqa: E402
from bench30_report import BEST, med, mean, rate_points, stats  # noqa: E402
from reserves_report import ALL_MIXES, RATES, codec_row, codec_runs, lines_of, seed_part, summary_of  # noqa: E402
from rtxntc_report import LEVEL  # noqa: E402

RUN_FILES = ["results/runs.jsonl", "results/runs_pc.jsonl", "results/runs_friend.jsonl"]
SEEDS3 = (0, 1, 2)
CODECS = {"v3": ("v3 (arm A)", SEEDS3, lambda key, s: "p29_%s_v3%s" % (key, seed_part(s))),
          "v3s": ("v3s (arm B)", SEEDS3, lambda key, s: "p29_%s_v3s%s" % (key, seed_part(s))),
          "v2": ("v2", (0,), lambda key, s: "p29_%s_v2%s" % (key, seed_part(s)))}
TEST_CODECS = {"v3": ("stand-in v3 = p21 v2", SEEDS3, lambda key, s: "p21_%s_v2%s" % (key, seed_part(s))),
               "v3s": ("stand-in v3s = p17 headline", SEEDS3, lambda key, s: "p17_bench30_%s_d2%s" % (key, seed_part(s))),
               "v2": ("stand-in v2 = p21 v2 seed 0", (0,), lambda key, s: "p21_%s_v2%s" % (key, seed_part(s)))}


def load():
    by_name = {}
    for path in RUN_FILES:
        for r in lines_of(path):
            by_name.setdefault(r["name"], []).append((path, r))
    layout_records = {(r["material"], r["texture"], r["block"]): r for r in lines_of("results/astc_layout_runs.jsonl")}
    default = lambda r: r["training_steps"] == 100000 and "genmips" not in r["name"]  # noqa: E731  the default recipe only
    ntc_records = [r for r in lines_of("results/rtxntc_int8_runs.jsonl") if default(r)]
    return by_name, layout_records, ntc_records


def missing_records(assets, codecs, by_name, layout_records, ntc_records):
    """Names of the missing records. It reads names and counts only, no value."""
    out = []
    astc = {}
    for (material, _texture, _block) in layout_records:
        astc[material] = astc.get(material, 0) + 1
    for asset in assets:
        key, material = asset.lower(), "acg_" + asset.lower()
        for _label, seeds, names in codecs.values():
            out += [names(key, s) for s in seeds if names(key, s) not in by_name]
        if astc.get(material, 0) < 54:
            out.append("ASTC of %s (%d of 54 encodes)" % (material, astc.get(material, 0)))
        rates = {r["requested_bpp"] for r in ntc_records if r["material"] == material}
        if len(rates) < RATES:
            out.append("RTXNTC of %s (%d of %d rates)" % (material, len(rates), RATES))
    return out


def row_of(asset, codecs, by_name, layout_records, ntc_records):
    key, material = asset.lower(), "acg_" + asset.lower()
    mixes = mixes_of(layout_records, material)
    assert len(mixes) == ALL_MIXES, "%s: %d ASTC mixes, not %d" % (material, len(mixes), ALL_MIXES)
    mine = [r for r in ntc_records if r["material"] == material]
    int8 = rate_points(mine, {BEST: mixes}, lambda r: r["int8"]["mips"])
    fp8 = rate_points(mine, {BEST: mixes}, lambda r: r["mips"])
    row = {"asset": asset, "material": material, "kind": re.sub(r"\d+[A-Z]?$", "", asset)}
    for codec, (_label, seeds, names) in codecs.items():
        runs = codec_runs(by_name, [names(key, s) for s in seeds])
        assert runs, "%s: a run of %s is missing" % (asset, codec)
        row[codec] = codec_row(runs, mixes, int8, fp8)
    return row


def counts(diffs):
    return {"above": sum(d >= LEVEL for d in diffs), "below": sum(d <= -LEVEL for d in diffs),
            "level": sum(-LEVEL < d < LEVEL for d in diffs)}


def word(diffs):
    """The word of RULE 2 for a list of per-material differences."""
    m, a, c = med(diffs), mean(diffs), counts(diffs)
    if m > LEVEL and a > LEVEL and c["above"] > c["below"]:
        return "win"
    if -LEVEL <= m <= LEVEL:
        return "level"
    if m < -LEVEL:
        return "loss"
    return "mixed"


def outcome(diffs):
    s = stats(diffs)
    return {"n": len(diffs), "min": s[0], "max": s[1], "median": s[2], "mean": s[3], **counts(diffs), "word": word(diffs)}


def build(assets, codecs, title, intro):
    by_name, layout_records, ntc_records = load()
    gaps = missing_records(assets, codecs, by_name, layout_records, ntc_records)
    if gaps:
        print("NOT COMPLETE: %d records are missing. Nothing is written, and no value is shown." % len(gaps))
        print("\n".join("  " + g for g in gaps[:40]) + ("\n  ..." if len(gaps) > 40 else ""))
        sys.exit(1)
    rows = [row_of(a, codecs, by_name, layout_records, ntc_records) for a in assets]
    vs = lambda c, k: [r[c]["int8"]["by_level"][k] for r in rows]  # noqa: E731  codec minus RTXNTC INT8 at level k
    res = {"primary_v3_level0": outcome([r["v3"]["int8"]["diff"] for r in rows]),
           "second_v3_level4": outcome(vs("v3", 4)),
           "v3_by_level": [outcome(vs("v3", k)) for k in range(6)],
           "v3s_minus_v3_level0": outcome([r["v3s"]["level"][0] - r["v3"]["level"][0] for r in rows]),
           "v3s_level0": outcome([r["v3s"]["int8"]["diff"] for r in rows]),
           "v3s_level4": outcome(vs("v3s", 4)),
           "v2_level0_seed0": outcome([r["v2"]["int8"]["diff"] for r in rows]),
           "v2_level4_seed0": outcome(vs("v2", 4)),
           "v3_minus_v2_by_level": [outcome([r["v3"]["level"][k] - r["v2"]["level"][k] for r in rows]) for k in range(6)]}
    summary = {c: summary_of(rows, c) for c in codecs}
    n = len(rows)
    bpp = {c: mean([r[c]["bpp"] for r in rows]) for c in codecs}
    label = {c: codecs[c][0] for c in codecs}
    line = lambda o: "median %+.2f dB, mean %+.2f dB, range %+.2f to %+.2f dB; above on %d, below on %d, level on %d (of %d)" % (  # noqa: E731
        o["median"], o["mean"], o["min"], o["max"], o["above"], o["below"], o["level"], o["n"])
    p, s4 = res["primary_v3_level0"], res["second_v3_level4"]
    out = ["# " + title, "", intro, "",
           "## The primary outcome (RULE 2)", "",
           "%s minus RTXNTC (INT8 weights), level 0, at %.3f chain bpp, mean of three seeds per material:" % (label["v3"], bpp["v3"]), "",
           "**%s. The word of the rule: %s.**" % (line(p), p["word"].upper()), "",
           "## The second outcome: mip level 4", "",
           "The same difference at mip level 4: %s." % line(s4), "",
           "## Arm B (RULE 2B)", "",
           "%s minus %s, level 0 (the price of the cheaper decoder of levels 0 and 1): median %+.2f dB, mean %+.2f dB, range %+.2f to %+.2f dB." % (
               label["v3s"], label["v3"], res["v3s_minus_v3_level0"]["median"], res["v3s_minus_v3_level0"]["mean"],
               res["v3s_minus_v3_level0"]["min"], res["v3s_minus_v3_level0"]["max"]),
           "%s minus RTXNTC (INT8), level 0, at %.3f chain bpp: %s. The word of the rule: %s." % (
               label["v3s"], bpp["v3s"], line(res["v3s_level0"]), res["v3s_level0"]["word"].upper()),
           "At mip level 4: %s." % line(res["v3s_level4"]), "",
           "## Also reported", ""]
    for c in codecs:
        i, a = summary[c]["int8"], summary[c]["astc"]
        out.append("- %s (%.3f chain bpp, seeds %s): levels 0 to 5 above the RTXNTC line: %d of %d. Against ASTC at equal memory, level 0: "
                   "median %+.2f dB, mean %+.2f dB, above ASTC on %d of %d. ASTC memory for its level-0 quality: median %.2fx, mean %.2fx%s." % (
                       label[c], bpp[c], ", ".join(str(x) for x in codecs[c][1]), i["levels_above"], i["levels_total"], a["gain"][2], a["gain"][3],
                       a["wins"], a["n"], a["ratio"][2], a["ratio"][3], " (%d ratios are lower bounds)" % a["bounds"] if a["bounds"] else ""))
    out += ["- %s minus RTXNTC (INT8), level 0, seed 0 only: %s." % (label["v2"], line(res["v2_level0_seed0"])),
            "- %s minus RTXNTC (INT8) by mip level, median (mean): %s." % (label["v3"], "; ".join(
                "level %d %+.2f (%+.2f)" % (k, o["median"], o["mean"]) for k, o in enumerate(res["v3_by_level"]))),
            "- %s (mean of three seeds) minus %s (seed 0) by mip level, median (mean): %s." % (label["v3"], label["v2"], "; ".join(
                "level %d %+.2f (%+.2f)" % (k, o["median"], o["mean"]) for k, o in enumerate(res["v3_minus_v2_by_level"]))),
            "- Scored from files: %s. Trained on: %s." % (
                "yes, every run" if all(r[c]["scored_from_files"] for r in rows for c in codecs) else "NO, not every run",
                "; ".join(sorted({d for r in rows for c in codecs for d in r[c]["device"]}))), "",
            "## Per material", "",
            "| material | kind | v3 level 0 | seed spread | v3 minus RTXNTC, level 0 | level 4 | v3s minus RTXNTC, level 0 | v3s minus v3, level 0 | v2 minus RTXNTC, level 0 (seed 0) | v3 over ASTC | ASTC memory for v3's quality |",
            "|" + "---|" * 11]
    for r in rows:
        a, b, v = r["v3"], r["v3s"], r["v2"]
        out.append("| %s | %s | %.2f | %.2f | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f | %s%.2fx |" % (
            r["asset"], r["kind"], a["level"][0], max(a["level0_per_seed"]) - min(a["level0_per_seed"]), a["int8"]["diff"],
            a["int8"]["by_level"][4], b["int8"]["diff"], b["level"][0] - a["level"][0], v["int8"]["diff"], a["astc"]["gain"],
            ">" if a["astc"]["bound"] else "", a["astc"]["ratio"]))
    out += ["", "Runs: %s." % "; ".join("%s %s to %s" % (c, min(x for r in rows for x in r[c]["runs"]), max(x for r in rows for x in r[c]["runs"])) for c in codecs),
            "What is not equal between the methods: codec A has three seeds (v2 one) and RTXNTC has one; RTXNTC's training is its "
            "default; the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run."]
    return out, {"order_of_stats": "min, max, median, mean", "materials": assets, "outcomes": res, "summary": summary, "rows": rows}


def main():
    if sys.argv[1:] == ["test"]:
        picks = json.load(open("textures/bench30/selection.json"))["picks"]
        out, _ = build(picks, TEST_CODECS, "TEST of scripts/holdout2_report.py on the benchmark materials, with stand-ins. Not a result.",
                       "The codec names below are stand-ins (see the docstring).")
        print("\n".join(out))
        return
    if sys.argv[1:]:
        raise SystemExit(__doc__)
    picks = json.load(open("textures/holdout2/selection.json"))["picks"]
    intro = ("Materials: the 30 picks of `textures/holdout2/selection.json`, drawn by `scripts/select_holdout2.py` before any run. "
             "No method had compressed them before their baselines (P28), and codec A ran on them only after v3 and v3s were frozen "
             "and these rules were committed (RULE 2 and RULE 2B in `experiments/p29_v3.py`). This report runs one time.")
    out, report = build(picks, CODECS, "The clean test of v3 on the second held-out set: v3, v3s and v2 against RTXNTC and ASTC -exhaustive, full mip chain, 2048", intro)
    open("results/figures/holdout2_table.md", "w", newline="\n").write("\n".join(out) + "\n")
    json.dump(report, open("results/holdout2_report.json", "w", newline="\n"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
