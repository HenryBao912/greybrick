"""Variants of the headline recipe (chain, decay 2, one 64,64 decoder, seed 0) under the headline rules: P13.8, P14.2.

Usage: scripts/variant_report.py TAIL OUT_NAME "TITLE"     e.g. _s192k longer_training_table "twice the steps"
Ours: the runs p12_6_chain_<material>_d2<TAIL>. Base: p12_6_chain_<material>_d2 (seed 0, 96,000 steps, 8 channels).
The rules are those of scripts/headline_report.py:
  equal chain memory  = ASTC's best mix whose mip-0 bpp is at most 0.75 x 1.01 x our chain bpp, with the same blocks on every level
  equal quality       = ASTC's cheapest mix whose level-0 PSNR reaches ours; memory ratio = its chain bpp / our chain bpp
ASTC -thorough: the measured mip-0 rows of results/runs.jsonl. ASTC -exhaustive: all 216 mixes (results/astc_exhaustive_mixes.json).
If ASTC has no mix that small (5 channels), "equal chain memory" uses ASTC's smallest mix (12x12 blocks everywhere) and the
table says how many more bits ASTC then has. If ASTC cannot reach our quality at all, the ratio prints "none".
Writes results/figures/<OUT_NAME>.md.
"""
import json
import math
import sys

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
SIZE = 2048
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def chain_bpp(blocks):
    """Bits of a full ASTC chain with these block sizes / texels of level 0: 128 bits per block on every level, exact."""
    return sum(128 * math.ceil((SIZE >> k) / int(b.split("x")[0])) ** 2 for k in range(12) for b in blocks) / SIZE ** 2


def compare(ours, flat, mixes):
    """The headline rules for one of our chain runs. Returns a dict; a missing ASTC candidate gives None."""
    cap = ours["bpp"] * 1.01 * 0.75
    floor = not any(m["bpp"] <= cap for m in mixes)        # ASTC cannot go as low as we do: give it its smallest setting
    eq_t = min(flat, key=lambda r: r["bpp"]) if floor else max((r for r in flat if r["bpp"] <= cap), key=lambda r: r["psnr_all"])
    eq_e = min(mixes, key=lambda m: m["bpp"]) if floor else max((m for m in mixes if m["bpp"] <= cap), key=lambda m: m["psnr"][0])
    enough_t = min((r for r in flat if r["psnr_all"] >= ours["psnr_all"]), key=lambda r: r["bpp"], default=None)
    enough_e = min((m for m in mixes if m["psnr"][0] >= ours["psnr_all"]), key=lambda m: m["bpp"], default=None)
    return {"gain_t": ours["psnr_all"] - eq_t["psnr_all"], "gain_e": ours["psnr_all"] - eq_e["psnr"][0],
            "astc_extra": eq_e["chain_bpp"] / ours["bpp"] - 1 if floor else None,
            "ratio_t": chain_bpp(enough_t["config"]["blocks"].values()) / ours["bpp"] if enough_t else None,
            "ratio_e": enough_e["chain_bpp"] / ours["bpp"] if enough_e else None,
            "above_e": sum(o["psnr_all"] > a for o, a in zip(ours["mips"], eq_e["psnr"]))}


def show(value, form):
    return "none" if value is None else form % value


def spread(values, form):
    v = [x for x in values if x is not None]
    if not v:
        return "no ASTC candidate on any material"
    text = "%s to %s, median %s" % (form % min(v), form % max(v), form % med(v))
    return text + (" (%d of %d materials; the others have no ASTC candidate)" % (len(v), len(values)) if len(v) < len(values) else "")


def main():
    tail, out_name, title = sys.argv[1], sys.argv[2], sys.argv[3]
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    last = lambda name: [r for r in runs if r["name"] == name][-1]  # noqa: E731
    all_mixes = json.load(open("results/astc_exhaustive_mixes.json"))
    rows = []
    for key, material in KEYS.items():
        flat = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == SIZE and r["mip"] == "0 only"]
        ours, base = last("p12_6_chain_%s_d2%s" % (key, tail)), last("p12_6_chain_%s_d2" % key)
        rows.append({"material": material, "ours": ours, "base": base, "new": compare(ours, flat, all_mixes[material]),
                     "old": compare(base, flat, all_mixes[material])})
    o = rows[0]["ours"]
    out = ["# The headline recipe, %s: chain, decay 2, one 64,64 decoder, 2048, eight materials, seed 0" % title, "",
           "This recipe: %d latent channels, %d steps, %.3f bpp for the whole chain. Headline recipe (the base): %d channels, %d steps, %.3f bpp." % (
               o["config"]["ch"], o["config"]["steps"], o["bpp"], rows[0]["base"]["config"]["ch"],
               rows[0]["base"]["config"]["steps"], rows[0]["base"]["bpp"]),
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, full chain.",
           "Rules as in `results/figures/headline_table.md`. One seed. This table changes no headline number."]
    extra = rows[0]["new"]["astc_extra"]
    if extra is not None:
        out.append("ASTC has no setting this small. \"Equal chain memory\" here is ASTC's smallest mix (12x12 blocks everywhere), which has %.0f%% more bits than our chain." % (100 * extra))
    out += ["",
           "| material | level 0 dB (run) | base level 0 dB (run) | change | levels 1 to 5 change, mean | seconds | level 0 over ASTC at equal chain memory: thorough, exhaustive | memory ratio at equal level-0 quality: thorough, exhaustive | the base's ratios | levels 0 to 5 above ASTC -exhaustive |",
           "|" + "---|" * 10]
    for r in rows:
        ours, base, new, old = r["ours"], r["base"], r["new"], r["old"]
        far = sum(a["psnr_all"] - b["psnr_all"] for a, b in zip(ours["mips"][1:], base["mips"][1:])) / (len(ours["mips"]) - 1)
        out.append("| %s | %.2f (%s) | %.2f (%s) | %+.2f | %+.2f | %.0f | %s, %s | %s, %s | %s, %s | %s |" % (
            r["material"], ours["psnr_all"], ours["run_id"], base["psnr_all"], base["run_id"], ours["psnr_all"] - base["psnr_all"], far,
            ours["seconds"], show(new["gain_t"], "%+.2f"), show(new["gain_e"], "%+.2f"), show(new["ratio_t"], "%.2fx"),
            show(new["ratio_e"], "%.2fx"), show(old["ratio_t"], "%.2fx"), show(old["ratio_e"], "%.2fx"), show(new["above_e"], "%d")))
    out.append("")
    if o["bpp"] == rows[0]["base"]["bpp"]:                 # the same file size: the change columns compare like with like
        out.append("Level 0 against the base: %s dB." % spread([r["ours"]["psnr_all"] - r["base"]["psnr_all"] for r in rows], "%+.2f"))
    else:
        out.append("The base is a different bitrate, so the two change columns show what the extra or missing bits do, not a like-for-like comparison.")
    out += ["Memory ratio against ASTC -thorough: %s. The base: %s." % (
                spread([r["new"]["ratio_t"] for r in rows], "%.2fx"), spread([r["old"]["ratio_t"] for r in rows], "%.2fx")),
            "Memory ratio against ASTC -exhaustive: %s. The base: %s." % (
                spread([r["new"]["ratio_e"] for r in rows], "%.2fx"), spread([r["old"]["ratio_e"] for r in rows], "%.2fx")),
            "Level 0 over ASTC -exhaustive at equal chain memory: %s dB." % spread([r["new"]["gain_e"] for r in rows], "%+.2f"),
            "Levels above ASTC -exhaustive: %d of %d." % (sum(r["new"]["above_e"] for r in rows), 6 * len(rows)),
            "Mean compression time: %.0f s. The base: %.0f s." % (
                sum(r["ours"]["seconds"] for r in rows) / len(rows), sum(r["base"]["seconds"] for r in rows) / len(rows))]
    open("results/figures/%s.md" % out_name, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
