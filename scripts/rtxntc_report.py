"""RTXNTC against ASTC -exhaustive and against codec A, from the records of scripts/rtxntc_compare.py.

Usage: scripts/rtxntc_report.py
Reads results/rtxntc_runs.jsonl (RTXNTC), results/astc_layout_mixes.json (every ASTC mix of the five texture layouts of P18;
results/astc_exhaustive_mixes.json, the 216 mixes of the three-texture layout of P13.5, when the first file does not exist),
results/headline_report.json and results/runs.jsonl (codec A, the headline runs, three seeds).
All three are full mip chains at 2048, scored by ntc.metrics.evaluate against the same reference chain.
Chain bpp = all bits of all levels / texels of level 0.

RTXNTC against ASTC, the rules of scripts/headline_report.py, for every RTXNTC rate:
  equal chain memory  = ASTC's best mix whose mip-0 bpp is at most 0.75 x 1.01 x the RTXNTC chain bpp
  equal quality       = ASTC's cheapest mix whose level-0 PSNR reaches RTXNTC's; memory ratio = its chain bpp / the RTXNTC chain bpp
RTXNTC against codec A, at codec A's one headline rate. RTXNTC has only a few rates, so two readings are given:
  measured run        = the best RTXNTC run whose chain bpp is at most 1.01 x codec A's (the rule above, turned round)
  interpolated        = RTXNTC's level PSNR at codec A's chain bpp, on a straight line between its two nearest runs
  equal quality       = the chain bpp at which that line reaches codec A's level-0 PSNR / codec A's chain bpp
                        (above 1: RTXNTC needs more memory; below 1: RTXNTC needs less)
The winner of a row is named from the interpolated level-0 difference. Under 0.2 dB it is called level: the
largest seed spread of codec A's level 0 is 0.19 dB.
The two weight sets. A .ntc file holds INT8 and FP8 weights. The decodes that are scored (Vulkan and CUDA) use the FP8 set.
ntc-cli prints its own level PSNR for both sets, and the records keep them (tool_reported.mip_psnr: INT8 first, then FP8).
results/rtxntc_int8_runs.jsonl (scripts/rtxntc_compare.py --int8) holds the same runs made again, and each new file scored two
times through the same Vulkan path: with the FP8 set and with the INT8 set. When that file has every rate of a material, the
INT8 reading of that material is the scored INT8 decode of the new runs, read at codec A's memory in the same way.
When it does not, the INT8 reading is an estimate: the tool's own difference between the two sets at level 0, added to the
scored FP8 value of each run.
Writes results/figures/rtxntc_table.md and results/rtxntc_report.json.
"""
import json
import os
import sys

LEVEL = 0.2   # dB. A smaller level-0 difference is not called a win for either side.
mean = lambda v: sum(v) / len(v)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def interp(points, x, key):
    """Value of key(point) at bpp x on the straight line between the two runs around x. None outside the runs."""
    for a, b in zip(points, points[1:]):
        if a["bpp"] <= x <= b["bpp"]:
            t = 0.0 if b["bpp"] == a["bpp"] else (x - a["bpp"]) / (b["bpp"] - a["bpp"])
            return key(a) + t * (key(b) - key(a))
    return None


def bpp_reaching(points, target):
    """Chain bpp at which the level-0 line first reaches target dB. Returns (bpp, note)."""
    if points[0]["level"][0] >= target:
        return points[0]["bpp"], "under"     # already reached at the lowest measured rate
    for a, b in zip(points, points[1:]):
        if a["level"][0] < target <= b["level"][0]:
            return a["bpp"] + (target - a["level"][0]) / (b["level"][0] - a["level"][0]) * (b["bpp"] - a["bpp"]), ""
    return points[-1]["bpp"], "over"         # not reached at the highest measured rate


def int8_more(record):
    """Level 0 with the INT8 weights minus level 0 with the FP8 weights, dB, by ntc-cli's own report of this run."""
    levels = record["tool_reported"]["mip_psnr"]
    return levels[0] - levels[len(levels) // 2]


def main():
    if not os.path.exists("results/rtxntc_runs.jsonl"):
        sys.exit("results/rtxntc_runs.jsonl does not exist. Run scripts/rtxntc_compare.py on a PC with an NVIDIA GPU first.")
    ntc = [json.loads(line) for line in open("results/rtxntc_runs.jsonl") if line.strip()]
    ntc = [r for r in ntc if r["training_steps"] == 100000 and "genmips" not in r["name"]]   # the default recipe only
    again = {}                                                                               # the same runs made again, FP8 and INT8 scored
    if os.path.exists("results/rtxntc_int8_runs.jsonl"):
        again = {r["name"]: r for r in (json.loads(line) for line in open("results/rtxntc_int8_runs.jsonl") if line.strip())}
    runs = {r["run_id"]: r for r in (json.loads(line) for line in open("results/runs.jsonl"))}
    best_layout = os.path.exists("results/astc_layout_mixes.json")
    mixes = json.load(open("results/astc_layout_mixes.json" if best_layout else "results/astc_exhaustive_mixes.json"))
    headline = json.load(open("results/headline_report.json"))
    ntc = [r for r in ntc if r["material"] in {h["material"] for h in headline["rows"]}]     # the file also holds the 30-material benchmark
    out_rows, rate_rows = [], []
    for h in headline["rows"]:
        material = h["material"]
        mine = [r for r in ntc if r["material"] == material]
        if not mine:
            continue
        # One point per requested rate: the mean over its seeds.
        points = []
        for rate in sorted({r["requested_bpp"] for r in mine}):
            same = [r for r in mine if r["requested_bpp"] == rate]
            points.append({"rate": rate, "bpp": mean([r["bpp"] for r in same]), "seeds": len(same), "runs": [r["run_id"] for r in same], "int8_more": mean([int8_more(r) for r in same]),
                           "level": [mean([r["mips"][k]["psnr_all"] for r in same]) for k in range(6)]})
        points.sort(key=lambda p: p["bpp"])
        # The same runs made again: one point per rate for each weight set, when every run of the material is there.
        new = [again.get(r["name"]) for r in mine]
        points_fp8 = points_int8 = None
        if all(new):
            rates = sorted({r["requested_bpp"] for r in new})
            at = lambda rate: [r for r in new if r["requested_bpp"] == rate]  # noqa: E731
            points_fp8 = sorted(({"bpp": mean([r["bpp"] for r in at(q)]), "level": [mean([r["mips"][k]["psnr_all"] for r in at(q)]) for k in range(6)]}
                                 for q in rates), key=lambda p: p["bpp"])
            points_int8 = sorted(({"bpp": mean([r["bpp"] for r in at(q)]), "level": [mean([r["int8"]["mips"][k]["psnr_all"] for r in at(q)]) for k in range(6)]}
                                  for q in rates), key=lambda p: p["bpp"])
        for p in points:
            under = [m for m in mixes[material] if m["bpp"] <= p["bpp"] * 1.01 * 0.75]
            reach = [m for m in mixes[material] if m["psnr"][0] >= p["level"][0]]
            eq = max(under, key=lambda m: m["psnr"][0]) if under else None
            enough = min(reach, key=lambda m: m["chain_bpp"]) if reach else None
            rate_rows.append({"material": material, **p, "gain_e": p["level"][0] - eq["psnr"][0] if eq else None,
                              "above_e": sum(a > b for a, b in zip(p["level"], eq["psnr"])) if eq else None,
                              "ratio_e": enough["chain_bpp"] / p["bpp"] if enough else None})
        # Codec A: the headline runs, seed means.
        a_bpp, a_level = h["bpp"], [mean([runs[i]["mips"][k]["psnr_all"] for i in h["runs"]]) for k in range(6)]
        astc_at_a = a_level[0] - mean(h["gain_b"] if best_layout and h.get("gain_b") else h["gain_e"])
        fit = [p for p in points if p["bpp"] <= a_bpp * 1.01]
        best = max(fit, key=lambda p: p["level"][0]) if fit else None
        line = [interp(points, a_bpp, lambda p, k=k: p["level"][k]) for k in range(6)]
        need, note = bpp_reaching(points, a_level[0])
        diff = a_level[0] - line[0] if line[0] is not None else (a_level[0] - best["level"][0] if best else None)
        line_int8 = interp(points, a_bpp, lambda p: p["level"][0] + p["int8_more"])
        name = lambda d: "not covered" if d is None else "level" if abs(d) < LEVEL else "codec A" if d > 0 else "RTXNTC"  # noqa: E731
        winner = name(diff)
        scored = None
        if points_int8:
            l_fp8, l_int8 = (interp(q, a_bpp, lambda p: p["level"][0]) for q in (points_fp8, points_int8))
            need8, note8 = bpp_reaching(points_int8, a_level[0])
            scored = {"runs": [r["run_id"] for r in new], "line_fp8": l_fp8, "line_int8": l_int8,
                      "diff_fp8": a_level[0] - l_fp8 if l_fp8 is not None else None, "diff_int8": a_level[0] - l_int8 if l_int8 is not None else None,
                      "a_above_line_int8": sum(a > interp(points_int8, a_bpp, lambda p, k=k: p["level"][k]) for k, a in enumerate(a_level)) if l_int8 is not None else None,
                      "need_bpp": need8, "need_note": note8, "ratio": need8 / a_bpp,
                      "int8_minus_fp8": [b["level"][0] - a["level"][0] for a, b in zip(points_fp8, points_int8)]}
            scored["winner"] = name(scored["diff_int8"])
        out_rows.append({"material": material, "a_bpp": a_bpp, "a_level": a_level, "a_runs": h["runs"], "astc_level0": astc_at_a,
                         "best": best, "line": line, "diff": diff, "diff_measured": a_level[0] - best["level"][0] if best else None,
                         "a_above_line": sum(a > b for a, b in zip(a_level, line)) if line[0] is not None else None,
                         "diff_int8": a_level[0] - line_int8 if line_int8 is not None else None, "int8_scored": scored,
                         "need_bpp": need, "need_note": note, "ratio": need / a_bpp, "winner": winner})
    if not out_rows:
        sys.exit("no RTXNTC record of the default recipe (100,000 steps, our mip chain) in results/rtxntc_runs.jsonl")
    first = ntc[0]
    out = ["# RTXNTC against ASTC -exhaustive and codec A, full mip chain, 2048", "",
           "RTXNTC: %s, on %s, %d training steps, seeds %s. Decode: %s." % (
               first["tool_version"], first["gpu"], first["training_steps"], ", ".join(str(s) for s in sorted({r["seed"] for r in ntc})),
               "; ".join(sorted({r["decode"] for r in ntc}))),
           "Mip levels: %s." % "; ".join(sorted({r["mip_source"] for r in ntc})),
           "All three methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Chain bpp = all bits of all levels / texels of level 0.",
           "ASTC: astcenc -exhaustive, %s." % ("the best mix of the five texture layouts of P18 (`results/figures/astc_layouts_table.md`)" if best_layout
                                               else "the best of the 216 mixes of the three-texture layout (P13.5)"),
           "Runs: `results/rtxntc_runs.jsonl` (%d records, %d materials). Rules: the docstring of `scripts/rtxntc_report.py`." % (len(ntc), len(out_rows)), "",
           "## At codec A's memory", "",
           "| material | chain bpp | ASTC -exhaustive level 0 | RTXNTC level 0, interpolated | codec A level 0, mean of %d seeds | codec A minus RTXNTC | the same against the best measured RTXNTC run at or under this memory | levels 0 to 5 where codec A is above RTXNTC | RTXNTC memory for codec A's level-0 quality | better |" % len(headline["seeds"]),
           "|" + "---|" * 10]
    f = lambda v, form="%.2f": "no run" if v is None else form % v  # noqa: E731
    for r in out_rows:
        measured = "no run at or under" if r["best"] is None else "%+.2f (%.2f dB at %.2f bpp)" % (r["diff_measured"], r["best"]["level"][0], r["best"]["bpp"])
        ratio = {"": "%.2fx (%.2f bpp)", "under": "at most %.2fx (reached at %.2f bpp, the lowest rate run)",
                 "over": "over %.2fx (not reached at %.2f bpp, the highest rate run)"}[r["need_note"]] % (r["ratio"], r["need_bpp"])
        out.append("| %s | %.2f | %.2f | %s | %.2f | %s | %s | %s | %s | %s |" % (
            r["material"], r["a_bpp"], r["astc_level0"], f(r["line"][0]), r["a_level"][0], f(r["diff"], "%+.2f"), measured,
            f(r["a_above_line"], "%d of 6"), ratio, r["winner"]))
    wins = {w: sum(r["winner"] == w for r in out_rows) for w in ("codec A", "RTXNTC", "level", "not covered")}
    diffs = [r["diff"] for r in out_rows if r["diff"] is not None]
    out += ["", "## Summary", "",
            "At equal chain memory, level 0, %d materials: codec A better on %d, RTXNTC better on %d, level (under %.1f dB) on %d%s." % (
                len(out_rows), wins["codec A"], wins["RTXNTC"], LEVEL, wins["level"],
                ", outside the rates that were run on %d" % wins["not covered"] if wins["not covered"] else "")]
    if diffs:
        out.append("Codec A minus RTXNTC: %+.2f to %+.2f dB, median %+.2f, mean %+.2f." % (min(diffs), max(diffs), med(diffs), mean(diffs)))
        d8 = [r["diff_int8"] for r in out_rows if r["diff_int8"] is not None]
        more = [p["int8_more"] for p in rate_rows]
        sc = [r["int8_scored"] for r in out_rows]
        if all(sc) and all(s["diff_int8"] is not None for s in sc):
            count = lambda key: tuple(sum(s[key] is not None and test(s[key]) for s in sc) for test in (  # noqa: E731
                lambda d: d >= LEVEL, lambda d: d <= -LEVEL, lambda d: abs(d) < LEVEL))
            gap, f8, i8 = [d for s in sc for d in s["int8_minus_fp8"]], [s["diff_fp8"] for s in sc], [s["diff_int8"] for s in sc]
            out.append("The numbers above use the first RTXNTC runs, decoded with its FP8 weights. The runs were made again and each new file was scored with "
                       "both weight sets (`results/rtxntc_int8_runs.jsonl`, %d runs). INT8 minus FP8 at level 0, same file: %+.2f to %+.2f dB, median %+.2f, mean %+.2f." % (
                           len(gap), min(gap), max(gap), med(gap), mean(gap)))
            out.append("New runs, FP8 weights: codec A minus RTXNTC %+.2f to %+.2f dB, median %+.2f, mean %+.2f; codec A better on %d, RTXNTC better on %d, level on %d." % (
                (min(f8), max(f8), med(f8), mean(f8)) + count("diff_fp8")))
            out.append("New runs, INT8 weights (a scored decode): codec A minus RTXNTC %+.2f to %+.2f dB, median %+.2f, mean %+.2f; codec A better on %d, RTXNTC better on %d, level on %d. "
                       "RTXNTC memory for codec A's level-0 quality: %.2fx to %.2fx, median %.2fx, mean %.2fx." % (
                           (min(i8), max(i8), med(i8), mean(i8)) + count("diff_int8") + (
                               min(s["ratio"] for s in sc), max(s["ratio"] for s in sc), med([s["ratio"] for s in sc]), mean([s["ratio"] for s in sc]))))
        elif d8:
            out.append("The scored RTXNTC decodes use its FP8 weights. By ntc-cli's own numbers its INT8 weights are %+.2f to %+.2f dB better at level 0 "
                       "(mean %+.2f, %d runs). With that added (an estimate, not a scored decode): codec A minus RTXNTC %+.2f to %+.2f dB, "
                       "median %+.2f, mean %+.2f; codec A better on %d, RTXNTC better on %d, level on %d." % (
                           min(more), max(more), mean(more), len(more), min(d8), max(d8), med(d8), mean(d8),
                           sum(d >= LEVEL for d in d8), sum(d <= -LEVEL for d in d8), sum(abs(d) < LEVEL for d in d8)))
        out.append("RTXNTC memory for codec A's level-0 quality: %.2fx to %.2fx, median %.2fx, mean %.2fx (above 1 means RTXNTC needs more)." % (
            min(r["ratio"] for r in out_rows), max(r["ratio"] for r in out_rows), med([r["ratio"] for r in out_rows]), mean([r["ratio"] for r in out_rows])))
        if wins["RTXNTC"] > wins["codec A"]:
            out.append("**RTXNTC wins this comparison.**")
        elif wins["RTXNTC"]:
            out.append("**RTXNTC wins on: %s.**" % ", ".join(r["material"] for r in out_rows if r["winner"] == "RTXNTC"))
        else:
            out.append("RTXNTC wins on no material in this table.")
    if all(r["int8_scored"] for r in out_rows):
        out += ["", "## At codec A's memory, RTXNTC with each of its two weight sets (the runs made again)", "",
                "| material | codec A level 0 | RTXNTC, first runs, FP8 | RTXNTC, new runs, FP8 | RTXNTC, new runs, INT8 | codec A minus RTXNTC INT8 | levels 0 to 5 where codec A is above RTXNTC INT8 | RTXNTC INT8 memory for codec A's level-0 quality | better, against INT8 |",
                "|" + "---|" * 9]
        for r in out_rows:
            s = r["int8_scored"]
            ratio = {"": "%.2fx", "under": "at most %.2fx", "over": "over %.2fx"}[s["need_note"]] % s["ratio"]
            out.append("| %s | %.2f | %s | %s | %s | %s | %s | %s | %s |" % (
                r["material"], r["a_level"][0], f(r["line"][0]), f(s["line_fp8"]), f(s["line_int8"]), f(s["diff_int8"], "%+.2f"),
                f(s["a_above_line_int8"], "%d of 6"), ratio, s["winner"]))
    out += ["", "## RTXNTC against ASTC -exhaustive, every rate that was run", "",
            "| material | rate asked | chain bpp | level 0 dB (runs) | level 0 over ASTC at equal chain memory | memory ratio at equal level-0 quality | levels 0 to 5 above ASTC | PSNR levels 1 to 5 |",
            "|" + "---|" * 8]
    for r in rate_rows:
        out.append("| %s | %g | %.2f | %.2f (%s) | %s | %s | %s | %s |" % (
            r["material"], r["rate"], r["bpp"], r["level"][0], ", ".join(r["runs"]),
            "ASTC has no mix this small" if r["gain_e"] is None else "%+.2f" % r["gain_e"],
            "ASTC does not reach it" if r["ratio_e"] is None else "%.2fx" % r["ratio_e"], "" if r["above_e"] is None else "%d" % r["above_e"],
            "  ".join("%.2f" % v for v in r["level"][1:])))
    out += ["", "What is not equal between the methods: RTXNTC groups mip levels and samples them in training in its own way; its",
            "training length is its default and was not tuned; codec A's recipe was chosen with these materials in view. The interpolated",
            "column is a straight line between two measured rates, not a run."]
    open("results/figures/rtxntc_table.md", "w").write("\n".join(out) + "\n")
    json.dump({"rows": out_rows, "rates": rate_rows}, open("results/rtxntc_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
