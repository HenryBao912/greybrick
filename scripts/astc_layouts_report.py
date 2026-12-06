"""ASTC with five texture layouts against codec A: every mix of block sizes of every layout, then the headline rules.

Usage: scripts/astc_layouts_report.py
Reads results/astc_layout_runs.jsonl (experiments/p18_astc_layouts.py: one record per material, texture and block size,
-exhaustive, levels 0 to 5) and results/headline_report.json (codec A's headline runs).
The textures of a layout are independent, so for a mix of block sizes the bits add and the squared errors add.
All-channel PSNR = the mean squared error over the 8 channels (color 3, normal 3, roughness 1, AO 1), as everywhere.

Writes
  results/astc_layout_mixes.json     per material, every mix of every layout: bpp of level 0, chain bpp, PSNR on levels 0 to 5.
                                     scripts/headline_report.py and scripts/rtxntc_report.py read it.
  results/figures/astc_layouts_table.md and results/astc_layouts_report.json
Check: the first layout is the one of P13.5; its mixes must equal results/astc_exhaustive_mixes.json.
"""
import itertools
import json
import math
import os

BLOCKS = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"]
LAYOUTS = {
    "three textures": ("color", "normal", "packed_rg0"),
    "three textures, AO and roughness as L+A": ("color", "normal", "packed_la"),
    "color+AO, normal XY+roughness": ("color_ao", "nxy_rough"),
    "color+roughness, normal XY+AO": ("color_rough", "nxy_ao"),
    "color, normal XY+roughness+AO": ("color", "nxy_rough_ao"),
}
FIRST = "three textures"
WEIGHT = {"color": 3, "normal": 3, "roughness": 1, "ao": 1}
mean = lambda v: sum(v) / len(v)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
psnr = lambda m: 10.0 * math.log10(1.0 / m) if m > 0 else 999.0  # noqa: E731  999 = no error (a constant map)


def chain_bpp(mix, size):
    """Bits of a full ASTC chain with these block sizes / texels of level 0: 128 bits per block on every level, exact."""
    levels = int(math.log2(size)) + 1
    return sum(128 * math.ceil((size >> k) / int(b.split("x")[0])) ** 2 for k in range(levels) for b in mix) / size ** 2


def mixes_of(records, material):
    """Every mix of every layout whose encodes are all there. records: {(material, texture, block): record}."""
    out = []
    for layout, textures in LAYOUTS.items():
        for mix in itertools.product(BLOCKS, repeat=len(textures)):
            parts = [records.get((material, t, b)) for t, b in zip(textures, mix)]
            if any(p is None for p in parts):
                continue
            size, levels = parts[0]["resolution"], parts[0]["levels"]
            held = sorted(k for p in parts for k in p["mse"])
            assert held == sorted(WEIGHT), (layout, held)                       # a layout holds each map once
            level_psnr = [psnr(sum(WEIGHT[k] * p["mse"][k][lv] for p in parts for k in p["mse"]) / 8.0) for lv in range(levels)]
            bits0 = sum(p["bits"][0] for p in parts)
            assert bits0 == sum(128 * math.ceil(size / int(b.split("x")[0])) ** 2 for b in mix)   # the bit count is exact
            maps = {k: psnr(sum(p["mse"][k][0] for p in parts if k in p["mse"])) for k in WEIGHT}     # level 0, per map
            out.append({"layout": layout, "textures": list(textures), "mix": list(mix), "bpp": bits0 / size ** 2,
                        "chain_bpp": chain_bpp(mix, size), "psnr": level_psnr, "maps": maps})
    return out


def frontier_bpp(mixes, target):
    """Chain bpp for exactly `target` dB at level 0, on straight lines between the mixes of ASTC's frontier. None if out of reach."""
    front, best = [], -1.0
    for m in sorted(mixes, key=lambda m: (m["chain_bpp"], -m["psnr"][0])):
        if m["psnr"][0] > best:
            front.append(m)
            best = m["psnr"][0]
    for lo, hi in zip(front, front[1:]):
        if lo["psnr"][0] <= target <= hi["psnr"][0]:
            t = (target - lo["psnr"][0]) / (hi["psnr"][0] - lo["psnr"][0])
            return lo["chain_bpp"] + t * (hi["chain_bpp"] - lo["chain_bpp"])
    return None


def rules(mixes, ours_bpp, ours_levels):
    """The two headline rules for one codec A run against a set of ASTC mixes."""
    eq = max((m for m in mixes if m["bpp"] <= ours_bpp * 1.01 * 0.75), key=lambda m: m["psnr"][0])       # equal chain memory
    reach = [m for m in mixes if m["psnr"][0] >= ours_levels[0]]
    enough = min(reach, key=lambda m: m["chain_bpp"]) if reach else None                                  # equal level-0 quality
    line = frontier_bpp(mixes, ours_levels[0])
    return {"equal_memory": eq, "gain": ours_levels[0] - eq["psnr"][0],
            "above": sum(o > a for o, a in zip(ours_levels, eq["psnr"])),
            "enough": enough, "ratio": enough["chain_bpp"] / ours_bpp if enough else None,
            "over": enough["psnr"][0] - ours_levels[0] if enough else None,
            "ratio_line": line / ours_bpp if line else None}


def main():
    records = {(r["material"], r["texture"], r["block"]): r for r in map(json.loads, open("results/astc_layout_runs.jsonl"))}
    runs = {r["run_id"]: r for r in map(json.loads, open("results/runs.jsonl"))}
    head = json.load(open("results/headline_report.json"))["rows"]
    old = json.load(open("results/astc_exhaustive_mixes.json")) if os.path.exists("results/astc_exhaustive_mixes.json") else {}
    dump, rows, worst = {}, [], 0.0
    for h in head:
        material = h["material"]
        mixes = mixes_of(records, material)
        if not mixes:
            continue
        dump[material] = mixes
        mine = {tuple(m["mix"]): m for m in mixes if m["layout"] == FIRST}
        for m in old.get(material, []):                                           # the first layout against P13.5
            if tuple(m["mix"]) in mine:
                worst = max(worst, max(abs(a - b) for a, b in zip(m["psnr"], mine[tuple(m["mix"])]["psnr"])))
        ours = [runs[i] for i in h["runs"]]
        row = {"material": material, "bpp": h["bpp"], "level0": mean(h["level0"]), "by_layout": {},
               "maps_ours": {k: mean([o["psnr_" + k] for o in ours]) for k in WEIGHT}}
        sets = {name: [m for m in mixes if m["layout"] == name] for name in LAYOUTS}
        sets["best of all layouts"] = mixes
        for name, mx in sets.items():
            if not mx:
                continue
            per_seed = [rules(mx, o["bpp"], [lv["psnr_all"] for lv in o["mips"]][:len(mx[0]["psnr"])]) for o in ours]
            first = per_seed[0]
            row["by_layout"][name] = {
                "gain": mean([p["gain"] for p in per_seed]), "above": [p["above"] for p in per_seed],
                "ratio": mean([p["ratio"] for p in per_seed]) if all(p["ratio"] for p in per_seed) else None,
                "ratio_per_seed": [p["ratio"] for p in per_seed],
                "ratio_line": mean([p["ratio_line"] for p in per_seed]) if all(p["ratio_line"] for p in per_seed) else None,
                "over": mean([p["over"] for p in per_seed]) if all(p["over"] is not None for p in per_seed) else None,
                "equal_memory": "%s: %s" % (first["equal_memory"]["layout"], " ".join(first["equal_memory"]["mix"])),
                "equal_memory_bpp": first["equal_memory"]["chain_bpp"], "equal_memory_maps": first["equal_memory"]["maps"],
                "enough": "%s: %s" % (first["enough"]["layout"], " ".join(first["enough"]["mix"])) if first["enough"] else None}
        rows.append(row)
    json.dump(dump, open("results/astc_layout_mixes.json", "w"))
    json.dump(rows, open("results/astc_layouts_report.json", "w"), indent=1)

    names = [n for n in list(LAYOUTS) + ["best of all layouts"] if all(n in r["by_layout"] for r in rows)]
    f = lambda v, form="%.2fx": "out of reach" if v is None else form % v  # noqa: E731
    out = ["# ASTC -exhaustive with five texture layouts against codec A, full mip chain, %d materials" % len(rows), "",
           "Codec A: the headline runs (4.57 chain bpp, mean of the seeds). ASTC: every mix of the six square block sizes of every layout,",
           "astcenc -exhaustive, levels 0 to 5 (`experiments/p18_astc_layouts.py`, records in `results/astc_layout_runs.jsonl`).",
           "Layouts: " + "; ".join("%s = %s" % (n, " + ".join(t)) for n, t in LAYOUTS.items()) + ".",
           "Normal XY textures are plain linear textures; Z is rebuilt from X and Y before scoring, as a shader does.",
           "Equal memory = ASTC's best mix whose chain is not larger than codec A's (level-0 bpp at most 0.75 x 1.01 x codec A's chain bpp).",
           "Equal quality = ASTC's cheapest mix that reaches codec A's level-0 PSNR; ratio = its chain bpp / codec A's.",
           "Check of the first layout against the mixes of P13.5 (`results/astc_exhaustive_mixes.json`): largest PSNR difference %.4f dB." % worst, "",
           "## Level 0 of codec A over ASTC at equal chain memory, dB", "",
           "| material | " + " | ".join(names) + " | best mix |", "|" + "---|" * (len(names) + 2)]
    for r in rows:
        out.append("| %s | " % r["material"] + " | ".join("%+.2f" % r["by_layout"][n]["gain"] for n in names)
                   + " | %s |" % r["by_layout"][names[-1]]["equal_memory"])
    out += ["", "## Memory ratio at equal level-0 quality (ASTC chain bpp / codec A chain bpp)", "",
            "| material | " + " | ".join(names) + " | cheapest mix (seed 0) | it is above codec A by (seed mean) |", "|" + "---|" * (len(names) + 3)]
    for r in rows:
        b = r["by_layout"][names[-1]]
        out.append("| %s | " % r["material"] + " | ".join(f(r["by_layout"][n]["ratio"]) for n in names)
                   + " | %s | %s |" % (b["enough"], f(b["over"], "%+.2f dB")))
    out += ["", "## Per map at equal chain memory, level 0: codec A minus the best ASTC mix of all layouts, dB", "",
            "The score that picks a mix, and codec A's training loss, is the error over all 8 channels together. A single map can be below ASTC.", "",
            "| material | color | normal | roughness | AO | all 8 channels |", "|---|---|---|---|---|---|"]
    below = []
    for r in rows:
        b = r["by_layout"][names[-1]]
        d = {k: r["maps_ours"][k] - b["equal_memory_maps"][k] for k in WEIGHT}
        below += ["%s %s (%+.2f)" % (r["material"], k, v) for k, v in d.items() if v < 0]
        out.append("| %s | %+.2f | %+.2f | %+.2f | %+.2f | %+.2f |" % (r["material"], d["color"], d["normal"], d["roughness"], d["ao"], b["gain"]))
    out += ["", "Codec A is below ASTC on %d of %d maps: %s." % (len(below), 4 * len(rows), "; ".join(below) if below else "none")]
    out += ["", "## Summary over the materials", "", "| | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    g = {n: [r["by_layout"][n]["gain"] for r in rows] for n in names}
    q = {n: [r["by_layout"][n]["ratio"] for r in rows] for n in names}
    ql = {n: [r["by_layout"][n]["ratio_line"] for r in rows] for n in names}
    ab = {n: sum(sum(r["by_layout"][n]["above"]) for r in rows) for n in names}
    total = sum(6 * len(r["by_layout"][names[0]]["above"]) for r in rows)
    rng = lambda v, form: "n/a" if any(x is None for x in v) else form % (min(v), max(v), med(v), mean(v))  # noqa: E731
    out += ["| level 0 at equal chain memory | " + " | ".join(rng(g[n], "%+.2f to %+.2f dB, median %+.2f, mean %+.2f") for n in names) + " |",
            "| memory ratio at equal level-0 quality | " + " | ".join(rng(q[n], "%.2fx to %.2fx, median %.2fx, mean %.2fx") for n in names) + " |",
            "| the same, on straight lines between ASTC's frontier mixes | " + " | ".join(rng(ql[n], "%.2fx to %.2fx, median %.2fx, mean %.2fx") for n in names) + " |",
            "| levels 0 to 5 above ASTC, all seeds | " + " | ".join("%d of %d" % (ab[n], total) for n in names) + " |", "",
            "The ratio in the second row uses a real mix, so ASTC is then above codec A by the amount in the last column of the table above it.",
            "The third row removes that step: it reads ASTC's memory at exactly codec A's quality from a straight line between two mixes. No texture can use such a mix; the row shows how much of the ratio is the step."]
    open("results/figures/astc_layouts_table.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
