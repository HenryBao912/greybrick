"""The clean test of P31 on the third held-out set: RULE C of experiments/p31_v3c.py.

Usage: scripts/holdout3_report.py         the report. It runs one time, after every record of the test is in the repo.
                                          If one record is missing, it prints only which records are missing (no value)
                                          and writes nothing.
       scripts/holdout3_report.py test    the same code on the 30 benchmark materials of P21, with stand-ins: "v3c" and
                                          "v3" = the v2 runs p21_<id>_v2 (three seeds), "v3sc" = the headline runs
                                          p17_bench30_<id>_d2 (three seeds), "v2" = p21_<id>_v2 seed 0. Printed only.
                                          It is a test of this script, not a result, and reads no record of the third set.
This script was written and committed before the first run of codec A on the third held-out set, from the text of the
rule only. Its comparison code is that of scripts/holdout2_report.py and scripts/reserves_report.py (imported).

An arm (v3c, v3sc) is in the report when the first pick has a record of it; then every record of it must be there.
v3 (three seeds) and v2 (seed 0) are always in it. The outcomes, as RULE C fixes them:
  1. For each arm, primary: arm minus RTXNTC (INT8) at level 0, at the arm's chain memory, mean of three seeds per
     material; over the 30: median, mean, the count above, below and level, and the word (win, level, loss, mixed).
  2. Second: the same difference at mip level 4.
  3. Third, the price of the smaller decoder: arm minus v3 at levels 0 to 5, and v3sc minus v3c at level 0.
  4. v3 minus RTXNTC in the same way: a second clean test of v3. v2 minus RTXNTC with seed 0.
  5. Also: levels 0 to 5 above RTXNTC, and each codec against ASTC (the best of 540 mixes of five layouts).
Writes results/figures/holdout3_table.md and results/holdout3_report.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench30_report import mean  # noqa: E402
from holdout2_report import SEEDS3, load, missing_records, outcome, row_of  # noqa: E402
from reserves_report import seed_part, summary_of  # noqa: E402

name_of = lambda tag: (lambda key, s: "p31_%s_%s%s" % (key, tag, seed_part(s)))  # noqa: E731
CODECS = {"v3c": ("v3c", SEEDS3, name_of("v3c")), "v3sc": ("v3sc", SEEDS3, name_of("v3sc")),
          "v3": ("v3", SEEDS3, name_of("v3")), "v2": ("v2", (0,), name_of("v2"))}
TEST_CODECS = {"v3c": ("stand-in v3c = p21 v2", SEEDS3, lambda key, s: "p21_%s_v2%s" % (key, seed_part(s))),
               "v3sc": ("stand-in v3sc = p17 headline", SEEDS3, lambda key, s: "p17_bench30_%s_d2%s" % (key, seed_part(s))),
               "v3": ("stand-in v3 = p21 v2", SEEDS3, lambda key, s: "p21_%s_v2%s" % (key, seed_part(s))),
               "v2": ("stand-in v2 = p21 v2 seed 0", (0,), lambda key, s: "p21_%s_v2%s" % (key, seed_part(s)))}
ARMS = ("v3c", "v3sc")


def build(assets, all_codecs, title, intro):
    by_name, layout_records, ntc_records = load()
    first = assets[0].lower()
    codecs = {c: v for c, v in all_codecs.items() if c not in ARMS or v[2](first, 0) in by_name}
    left_out = [c for c in ARMS if c not in codecs]
    gaps = missing_records(assets, codecs, by_name, layout_records, ntc_records)
    if gaps or not any(c in codecs for c in ARMS):
        print("NOT COMPLETE: %d records are missing%s. Nothing is written, and no value is shown." % (
            len(gaps), "" if any(c in codecs for c in ARMS) else ", and no arm has a record"))
        print("\n".join("  " + g for g in gaps[:40]) + ("\n  ..." if len(gaps) > 40 else ""))
        sys.exit(1)
    rows = [row_of(a, codecs, by_name, layout_records, ntc_records) for a in assets]
    label = {c: codecs[c][0] for c in codecs}
    bpp = {c: mean([r[c]["bpp"] for r in rows]) for c in codecs}
    vs = lambda c, k: [r[c]["int8"]["by_level"][k] for r in rows]  # noqa: E731  codec minus RTXNTC INT8 at level k
    minus = lambda a, b, k: [r[a]["level"][k] - r[b]["level"][k] for r in rows]  # noqa: E731
    res = {"left_out": left_out}
    for c in codecs:
        res[c] = {"level0": outcome([r[c]["int8"]["diff"] for r in rows]), "by_level": [outcome(vs(c, k)) for k in range(6)]}
        if c in ARMS:
            res[c]["minus_v3_by_level"] = [outcome(minus(c, "v3", k)) for k in range(6)]
    if "v3c" in codecs and "v3sc" in codecs:
        res["v3sc_minus_v3c_level0"] = outcome(minus("v3sc", "v3c", 0))
    res["v3_minus_v2_by_level"] = [outcome(minus("v3", "v2", k)) for k in range(6)]
    summary = {c: summary_of(rows, c) for c in codecs}
    line = lambda o: "median %+.2f dB, mean %+.2f dB, range %+.2f to %+.2f dB; above on %d, below on %d, level on %d (of %d)" % (  # noqa: E731
        o["median"], o["mean"], o["min"], o["max"], o["above"], o["below"], o["level"], o["n"])
    levels = lambda os_: "; ".join("level %d %+.2f (%+.2f)" % (k, o["median"], o["mean"]) for k, o in enumerate(os_))  # noqa: E731
    out = ["# " + title, "", intro, ""]
    if left_out:
        out += ["Left out of this test by RULE B (the development check): %s." % ", ".join(left_out), ""]
    for c in [a for a in ARMS if a in codecs]:
        o = res[c]
        out += ["## %s (%.3f chain bpp)" % (label[c], bpp[c]), "",
                "Primary, %s minus RTXNTC (INT8 weights), level 0, mean of three seeds per material:" % label[c], "",
                "**%s. The word of the rule: %s.**" % (line(o["level0"]), o["level0"]["word"].upper()), "",
                "Second, the same difference at mip level 4: %s." % line(o["by_level"][4]), "",
                "Third, %s minus %s by mip level, median (mean): %s." % (label[c], label["v3"], levels(o["minus_v3_by_level"])), ""]
    if "v3sc_minus_v3c_level0" in res:
        o = res["v3sc_minus_v3c_level0"]
        out += ["%s minus %s at level 0 (the price of the smaller decoder of levels 0 and 1): median %+.2f dB, mean %+.2f dB, range %+.2f to %+.2f dB." % (
            label["v3sc"], label["v3c"], o["median"], o["mean"], o["min"], o["max"]), ""]
    o = res["v3"]
    out += ["## %s (%.3f chain bpp): a second clean test" % (label["v3"], bpp["v3"]), "",
            "%s minus RTXNTC (INT8), level 0: %s. The word of the rule: %s." % (label["v3"], line(o["level0"]), o["level0"]["word"].upper()),
            "At mip level 4: %s." % line(o["by_level"][4]), "",
            "## Also reported", ""]
    for c in codecs:
        i, a = summary[c]["int8"], summary[c]["astc"]
        out.append("- %s (%.3f chain bpp, seeds %s): levels 0 to 5 above the RTXNTC line: %d of %d. Against ASTC at equal memory, level 0: "
                   "median %+.2f dB, mean %+.2f dB, above ASTC on %d of %d. ASTC memory for its level-0 quality: median %.2fx, mean %.2fx%s." % (
                       label[c], bpp[c], ", ".join(str(x) for x in codecs[c][1]), i["levels_above"], i["levels_total"], a["gain"][2], a["gain"][3],
                       a["wins"], a["n"], a["ratio"][2], a["ratio"][3], " (%d ratios are lower bounds)" % a["bounds"] if a["bounds"] else ""))
    for c in codecs:
        out.append("- %s minus RTXNTC (INT8) by mip level, median (mean)%s: %s." % (label[c], ", seed 0 only" if c == "v2" else "", levels(res[c]["by_level"])))
    out += ["- %s (mean of three seeds) minus %s (seed 0) by mip level, median (mean): %s." % (label["v3"], label["v2"], levels(res["v3_minus_v2_by_level"])),
            "- Scored from files: %s. Trained on: %s." % (
                "yes, every run" if all(r[c]["scored_from_files"] for r in rows for c in codecs) else "NO, not every run",
                "; ".join(sorted({d for r in rows for c in codecs for d in r[c]["device"]}))), "",
            "## Per material: level 0 minus RTXNTC (INT8), and mip level 4 in brackets", "",
            "| material | kind | " + " | ".join(label[c] for c in codecs) + " | " + " | ".join("%s minus %s, level 0" % (label[c], label["v3"]) for c in ARMS if c in codecs) + " |",
            "|" + "---|" * (2 + len(codecs) + sum(c in codecs for c in ARMS))]
    for r in rows:
        out.append("| %s | %s | %s | %s |" % (
            r["asset"], r["kind"], " | ".join("%+.2f (%+.2f)" % (r[c]["int8"]["diff"], r[c]["int8"]["by_level"][4]) for c in codecs),
            " | ".join("%+.2f" % (r[c]["level"][0] - r["v3"]["level"][0]) for c in ARMS if c in codecs)))
    out += ["", "Runs: %s." % "; ".join("%s %s to %s" % (c, min(x for r in rows for x in r[c]["runs"]), max(x for r in rows for x in r[c]["runs"])) for c in codecs),
            "What is not equal between the methods: codec A has three seeds (v2 one) and RTXNTC has one; RTXNTC's training is its "
            "default; the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run. On another "
            "GPU, RTXNTC with the same seed differed by up to 0.4 dB at level 0 and 1.5 dB at levels 4 and 5 (results/rtxntc_int8_runs_pod.jsonl)."]
    return out, {"order_of_stats": "min, max, median, mean", "materials": assets, "outcomes": res, "summary": summary, "rows": rows}


def main():
    if sys.argv[1:] == ["test"]:
        picks = json.load(open("textures/bench30/selection.json"))["picks"]
        out, _ = build(picks, TEST_CODECS, "TEST of scripts/holdout3_report.py on the benchmark materials, with stand-ins. Not a result.",
                       "The codec names below are stand-ins (see the docstring).")
        print("\n".join(out))
        return
    if sys.argv[1:]:
        raise SystemExit(__doc__)
    picks = json.load(open("textures/holdout3/selection.json"))["picks"]
    intro = ("Materials: the 30 picks of `textures/holdout3/selection.json`, drawn by `scripts/select_holdout3.py` before any run. "
             "No method had compressed them before their baselines, and codec A ran on them only after the arms and these rules "
             "were committed (RULE B and RULE C in `experiments/p31_v3c.py`). This report runs one time.")
    out, report = build(picks, CODECS, "The clean test of v3c and v3sc on the third held-out set, with v3 and v2: against RTXNTC and ASTC -exhaustive, full mip chain, 2048", intro)
    open("results/figures/holdout3_table.md", "w", newline="\n").write("\n".join(out) + "\n")
    json.dump(report, open("results/holdout3_report.json", "w", newline="\n"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
