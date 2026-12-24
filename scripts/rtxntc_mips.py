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
        print(report_text(read_lines(args.out)))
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
