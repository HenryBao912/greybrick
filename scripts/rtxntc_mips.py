"""P43 for RTXNTC: mip levels made from the decoded level 0 of a .ntc file, against the levels that the file decodes.

The same filters and the same scoring as for the v3c files (ntc/mip_filters.py, experiments/p43_mips.py). Needs numpy and
pillow, no PyTorch: it runs on the pod that has ntc-cli (scripts/pod_p43.sh).

  rtxntc_mips.py score --folder DIR --material NAME --weights FP8|INT8 [--name NAME] [--runs FILE] [--out FILE]
      DIR: decoded images as scripts/rtxntc_compare.py reads them (color.png, mips/color.01.png ...). Appends one record
      for this file and weight set to results/rtxntc_made_mips_runs.jsonl (ids m0001, ...). A record that is there is not
      made again.
      --runs: the log of rtxntc_compare.py for these folders (on the pod results/rtxntc_int8_runs.jsonl). The own levels
      0 to 5 must be within 0.01 dB of its record with the same name and weights, and the rate and size come from it.
  rtxntc_mips.py report [--out FILE]
      Medians for each asked rate and weight set, the YES or NO lines of the rule for information, and v3c next to them
      from results/made_mips.json if that file is there. No value is interpolated between rates.

THE RULE FOR RTXNTC, written on 25 Dec 2026 after the v3c result of P43 and before any RTXNTC mip level was made. Henry saw these
lines in chat and then said to start the pod. Question: does the README's advantage of v3c at the small levels stay when a
device makes the mips of an RTXNTC file from its decoded level 0?
  Files: the eight development materials, RTXNTC asked at 3.75 and 5.0 bpp (chain about 4.03 and 5.37, v3c has 4.67), seed 1, INT8 weights.
  Figure, for each of the levels 2 to 5 and each rate: the median over the eight materials of
      PSNR(v3c, own level) - PSNR(RTXNTC, level made from its level 0), filter "stored", eight channels, in dB.
    HOLDS  every figure is above 0 (four levels, two rates).
    GONE   the figures of the levels 4 and 5 are 0 or below at both rates.
    PART   all other cases.
  Also reported: the same with the made levels of v3c, FP8 weights, level 1, each material, and own levels against own levels.
  Known before: the v3c side of every figure, and the own levels of RTXNTC from another run of the same settings.
  Guess (Claude Opus 5.6): PART a little more likely than GONE, HOLDS very unlikely. At 5.0 bpp every figure is below 0. At 3.75 bpp
  level 4 or 5 is near 0.

THE RESULT, added on 25 Dec 2026 after the one run (RTX 4090, driver 595.112.13, 16 files, 32 records, no failure;
results/figures/rtxntc_made_mips_table.txt). Separate filter and PSNR code on the raw PNGs gives the same numbers.
  The word: GONE. v3c own minus RTXNTC made, levels 2 to 5: -5.04, -4.96, -1.04, -1.35 dB at 3.75 bpp and -6.25, -5.83, -1.90,
    -2.00 dB at 5.0 bpp. v3c is above on two materials at levels 4 and 5 (WoodFloor051, Fabric061).
  RTXNTC gains more from made levels than v3c: made is better than own on 8 of 8 at every level from 1 to 5, both rates.
  Both with made levels, at the memory of v3c (4.67 bpp, a straight line between the two rates, not in the rule): +0.48, -0.43, -0.43,
    -0.32, -0.22 dB for the levels 1 to 5. Level 0: +1.23 dB, v3c is above on 7 of 8. So the lead of v3c at level 0 does not reach the
    small levels.
  Guesses: every figure below 0 at 5.0 bpp was right. PART more likely than GONE, and a level near 0 at 3.75 bpp, were wrong.
  Limits: development materials (they favor v3c), one seed, PSNR. RTXNTC levels move by up to 2 dB between two runs of the same
    settings (levels 4 and 5, this run against i0001 to i0048), the made ones less, because they come from level 0.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import rtxntc_compare as rc                                           # noqa: E402
from ntc import mip_filters as mf                                     # noqa: E402

OUT = os.path.join(ROOT, "results", "rtxntc_made_mips_runs.jsonl")
V3C = os.path.join(ROOT, "results", "made_mips.json")


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def against_runs(path, name, weights, levels):
    """The record of rtxntc_compare.py for this file. The own levels must be its levels: this finds a wrong folder."""
    found = [r for r in read_lines(path) if r["name"] == name]
    assert found, "%s has no record with the name %s" % (path, name)
    rec = found[-1]
    theirs = rec["int8"]["mips"] if weights == "INT8" else rec["mips"]
    off = [abs(e["own_psnr"] - t["psnr_all"]) for e, t in zip(levels, theirs)]
    assert len(off) >= 6 and max(off) <= 0.01, "%s %s: the folder is up to %.4f dB from the record %s" % (
        name, weights, max(off), rec["run_id"])
    return {"compare_run_id": rec["run_id"], "requested_bpp": rec["requested_bpp"], "seed": rec["seed"], "bpp": rec["bpp"],
            "bytes": rec["bytes"], "file_bytes": rec["file_bytes"], "training_steps": rec["training_steps"],
            "gpu": rec.get("gpu"), "tool_version": rec.get("tool_version")}


def score_folder(folder, material, weights, ref, name=None, runs=None, out=None):
    """One record. ref: the reference chain of the material (stored)."""
    out = out or OUT
    name = name or os.path.basename(os.path.normpath(folder))
    have = read_lines(out)
    if any(r["name"] == name and r["weights"] == weights for r in have):
        print("skip %s %s (already in %s)" % (name, weights, os.path.basename(out)))
        return None
    own = rc.load_decoded(folder, len(ref))
    levels = mf.score(ref, mf.light(ref[0]), own)
    rec = {"run_id": "m%04d" % (len(have) + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "rtxntc", "name": name,
           "material": material, "weights": weights, "folder": folder}
    if runs:
        rec.update(against_runs(runs, name, weights, levels))
    rec["levels"] = levels
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "a", newline="\n") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")
    print("%s %-40s %-4s gain of made levels 1-5: %s dB" % (rec["run_id"], name, weights, " ".join(
        "exact" if levels[k]["gain"] is None else "%+.2f" % levels[k]["gain"] for k in mf.WORD_LEVELS)))
    return rec


def block(title, records):
    """The lines of one method, rate and weight set. records: {material: {"levels": [...]}}."""
    out = [title + " (%d materials)" % len(records)]
    for key, label in (("stored", "stored"), ("gain_each", "light, gain_each")):
        table = mf.gains(records, key)
        for k in mf.WORD_LEVELS:
            values = [table[m][k] for m in table]
            if any(v is None for v in values):
                out.append("  %-16s level %d: an exact level, no median" % (label, k))
                continue
            line = "  %-16s level %d: median gain %+.2f dB, smallest %+.2f, made better on %d of %d" % (
                label, k, mf.median(values), min(values), sum(v > 0 for v in values), len(values))
            if key == "stored":
                own = [r["levels"][k]["own_psnr"] for r in records.values()]
                made = [r["levels"][k]["made_psnr"] for r in records.values()]
                line += " | median PSNR own %.2f, made %.2f" % (mf.median(own), mf.median(made))
            out.append(line)
        try:
            out.append("  %-16s the lines of the rule (for information): %s" % (label, mf.word(table)))
        except (AssertionError, ValueError) as fault:
            out.append("  %-16s no YES or NO: %s" % (label, fault))
    return out


def report_text(records, v3c_path=None):
    groups = {}
    for r in records:
        groups.setdefault((r.get("requested_bpp"), r["weights"]), {})[r["material"]] = r
    out = []
    for (rate, weights), group in sorted(groups.items(), key=lambda g: (g[0][0] or 0, g[0][1])):
        title = "RTXNTC, %s, %s weights" % ("asked %g bpp" % rate if rate else "rate not recorded", weights)
        if all("bpp" in r for r in group.values()):
            title += ", chain bpp %s" % ", ".join("%.3f" % b for b in sorted({r["bpp"] for r in group.values()}))
        out += block(title, group) + [""]
    v3c_path = v3c_path or V3C
    if os.path.exists(v3c_path):
        with open(v3c_path) as f:
            out += block("v3c, from %s" % os.path.basename(v3c_path), json.load(f)["materials"])
    else:
        out.append("v3c: %s is not here, so nothing is next to these numbers." % os.path.basename(v3c_path))
    return "\n".join(out)


RULE_RATES, RULE_LEVELS = (3.75, 5.0), (2, 3, 4, 5)


def against_v3c(records, v3c, weights, rate, ours, theirs):
    """{level: {material: v3c minus RTXNTC}} for the levels 1 to 5. ours, theirs: "own_psnr" or "made_psnr"."""
    group = {r["material"]: r for r in records if r["weights"] == weights and r.get("requested_bpp") == rate}
    assert len(v3c) == mf.MATERIALS_IN_WORD and set(group) == set(v3c), "%s at %s bpp: %d of the %d materials" % (
        weights, rate, len(set(group) & set(v3c)), len(v3c))
    return {k: {m: v3c[m]["levels"][k][ours] - group[m]["levels"][k][theirs] for m in v3c} for k in mf.WORD_LEVELS}


def rtxntc_word(figures):
    """HOLDS, GONE or PART from {(rate, level): median}, unrounded."""
    assert set(figures) == {(b, k) for b in RULE_RATES for k in RULE_LEVELS}
    if all(v > 0 for v in figures.values()):
        return "HOLDS"
    return "GONE" if all(figures[b, k] <= 0 for b in RULE_RATES for k in (4, 5)) else "PART"


def rule_text(records, v3c):
    """The word of the rule for RTXNTC and the tables behind it."""
    main_table = {b: against_v3c(records, v3c, "INT8", b, "own_psnr", "made_psnr") for b in RULE_RATES}
    word = rtxntc_word({(b, k): mf.median(main_table[b][k].values()) for b in RULE_RATES for k in RULE_LEVELS})
    out = ["THE WORD FOR RTXNTC: %s. Figure: v3c own level minus RTXNTC level made from its level 0, INT8, median of eight, dB." % word, ""]
    for weights in ("INT8", "FP8"):
        for ours, theirs, label in (("own_psnr", "made_psnr", "v3c own - RTXNTC made"), ("made_psnr", "made_psnr", "v3c made - RTXNTC made"),
                                    ("own_psnr", "own_psnr", "v3c own - RTXNTC own")):
            for b in RULE_RATES:
                t = against_v3c(records, v3c, weights, b, ours, theirs)
                out.append("%-23s %-4s asked %.2f bpp  " % (label, weights, b) + "  ".join(
                    "L%d %+.2f (%d of 8 above 0)" % (k, mf.median(t[k].values()), sum(v > 0 for v in t[k].values())) for k in mf.WORD_LEVELS))
        out.append("")
    for b in RULE_RATES:
        out.append("Each material, v3c own - RTXNTC made, INT8, asked %.2f bpp, levels 1 to 5:" % b)
        out += ["  %-20s " % m + " ".join("%+7.2f" % main_table[b][k][m] for k in mf.WORD_LEVELS) for m in v3c] + [""]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description="Mip levels made from the decoded level 0 of RTXNTC files.")
    p.add_argument("mode", choices=("score", "report"))
    p.add_argument("--folder", help="decoded images of one file and one weight set")
    p.add_argument("--material", help="folder in textures/")
    p.add_argument("--weights", choices=("FP8", "INT8"))
    p.add_argument("--name", help="name of the .ntc file (default: the folder name without _vk or _vk_int8)")
    p.add_argument("--runs", help="log of rtxntc_compare.py to check the folder against")
    p.add_argument("--out", default=OUT)
    args = p.parse_args()
    if args.mode == "report":
        records = read_lines(args.out)
        if os.path.exists(V3C):                                         # on the Mac. The pod has no v3c numbers
            with open(V3C) as f:
                print(rule_text(records, json.load(f)["materials"]))
        print(report_text(records))
        return
    if not (args.folder and args.material and args.weights):
        raise SystemExit("score needs --folder, --material and --weights")
    name = args.name
    if not name:
        name = os.path.basename(os.path.normpath(args.folder))
        for end in ("_vk_int8", "_vk"):
            if name.endswith(end):
                name = name[:-len(end)]
                break
    score_folder(args.folder, args.material, args.weights, rc.reference_chain(args.material), name, args.runs, args.out)


if __name__ == "__main__":
    main()
