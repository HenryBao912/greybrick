"""P15.1: decode on load (加载时转码). Reads the records of experiments/p15_1_decode_on_load.py and writes the table.

Usage: scripts/decode_on_load_report.py
Three ways to show one material, all scored against the uncompressed reference, all-channel PSNR:
  (a) ours        our chain file decoded directly (the headline number; needs our decoder at run time)
  (b) transcode   our chain file decoded once at load, then every level encoded to ASTC (run time = plain ASTC)
  (c) direct      ASTC encoded from the original (what a game ships today)
Part 1: (a), (b), (c) at the ASTC mix of equal chain memory (the headline's -thorough mix).
Part 2 (the trade): for a product that would ship direct ASTC mix D, the transcode replaces it if some runtime mix R
  reaches D's level-0 quality. Download ratio = chain bpp of D / our chain bpp. Runtime cost = chain bpp of R / chain bpp of D.
  D is taken only from ASTC's own frontier (no other mix is both smaller and better): nobody ships a wasteful mix.
  For each cap on the runtime cost, the best download ratio over those D. Both sides encoded with -exhaustive, all 216 mixes.
Part 3: what the encoder effort at load time does to quality and to load time.
Writes results/figures/decode_on_load_table.md and results/decode_on_load_report.json.
"""
import itertools
import json
import math

BLOCKS, LEVELS, SIZE = ["4x4", "5x5", "6x6", "8x8", "10x10", "12x12"], 6, 2048
KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054", "woodfloor051": "acg_woodfloor051",
        "fabric061": "acg_fabric061", "rock035": "acg_rock035", "bark012": "acg_bark012", "standin2k": "standin_bricks"}
CAPS = (1.0, 1.25, 1.5, 2.0)
TEXTURES = ("color", "normal", "packed")
psnr = lambda m: 10.0 * math.log10(1.0 / m)  # noqa: E731
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def chain_bpp(mix):
    """Bits of a full ASTC chain with these block sizes / texels of level 0: 128 bits per block on every level, exact."""
    return sum(128 * math.ceil((SIZE >> k) / int(b.split("x")[0])) ** 2 for k in range(12) for b in mix) / SIZE ** 2


def level_psnr(table, k, mix):
    """All-channel PSNR of a mix on level k from the three independent textures: 3 + 3 + 1 + 1 channels, equal weight."""
    c, n, p = (table[k][t][b]["mse"] for t, b in zip(TEXTURES, mix))
    return psnr((3 * c[0] + 3 * n[0] + p[0] + p[1]) / 8.0)


def seconds(table, mix):
    """astcenc's encode time for levels 0 to 5 of this mix (three textures)."""
    return sum(table[k][t][b]["seconds"] for k in range(LEVELS) for t, b in zip(TEXTURES, mix))


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    by_id = {r["run_id"]: r for r in runs}
    last = lambda name: [r for r in runs if r["name"] == name][-1]  # noqa: E731
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}
    direct_exh = json.load(open("results/astc_exhaustive_mixes.json"))
    rows = []
    for key, material in KEYS.items():
        ours = last("p12_6_chain_%s_d2" % key)
        a = [m["psnr_all"] for m in ours["mips"][:LEVELS]]
        rec = lambda source, effort: last("p15_1_%s_%s%s" % (key, source, effort))  # noqa: E731
        # Part 1: the headline's equal-memory mix, -thorough on both sides.
        mix = tuple(by_id[same[material]]["config"]["blocks"][t] for t in TEXTURES)
        b = [level_psnr(rec("ours", "-thorough")["table"], k, mix) for k in range(LEVELS)]
        c = [level_psnr(rec("original", "-thorough")["table"], k, mix) for k in range(LEVELS)]
        published = [m["psnr_all"] for m in by_id[same[material]]["mips"][:LEVELS]]
        assert max(abs(x - y) for x, y in zip(c, published)) < 0.02, "the direct encode must reproduce the published ASTC chain"
        # Part 2: all 216 mixes, -exhaustive on both sides.
        t_exh = rec("ours", "-exhaustive")["table"]
        trans = [{"mix": m, "bpp": chain_bpp(m), "q": level_psnr(t_exh, 0, m)} for m in itertools.product(BLOCKS, repeat=3)]
        direct = [{"mix": tuple(m["mix"]), "bpp": m["chain_bpp"], "q": m["psnr"][0]} for m in direct_exh[material]]
        frontier = [d for d in direct if not any(o["bpp"] <= d["bpp"] and o["q"] > d["q"] for o in direct)]   # ASTC's efficient mixes
        d_eq = min((d for d in direct if d["q"] >= a[0]), key=lambda d: d["bpp"])               # direct ASTC that matches our level 0
        at_eq = max((t for t in trans if t["bpp"] <= d_eq["bpp"]), key=lambda t: t["q"])      # the best transcode in that runtime memory
        # The smallest runtime cost over every efficient direct mix (not only the ones the caps below pick).
        least = min((min(t["bpp"] for t in trans if t["q"] >= d["q"]) / d["bpp"] for d in frontier if any(t["q"] >= d["q"] for t in trans)), default=None)
        trade = {}
        for cap in CAPS:
            best = None
            for d in frontier:
                fits = [t for t in trans if t["bpp"] <= cap * d["bpp"] * (1 + 1e-9) and t["q"] >= d["q"]]
                if fits and (best is None or d["bpp"] > best["d"]["bpp"]):
                    best = {"d": d, "r": min(fits, key=lambda t: t["bpp"])}
            trade[str(cap)] = None if best is None else {
                "download_ratio": best["d"]["bpp"] / ours["bpp"], "runtime_cost": best["r"]["bpp"] / best["d"]["bpp"],
                "quality": best["d"]["q"], "below_ours_db": a[0] - best["d"]["q"], "direct_mix": best["d"]["mix"], "runtime_mix": best["r"]["mix"]}
        # Part 3: encoder effort at load time, at the runtime mix of the 1.5x trade (or the equal-quality mix if there is none).
        r_mix = tuple(trade["1.5"]["runtime_mix"]) if trade["1.5"] else d_eq["mix"]
        effort = {e: {"q": level_psnr(rec("ours", e)["table"], 0, r_mix), "seconds": seconds(rec("ours", e)["table"], r_mix)}
                  for e in ("-fastest", "-fast", "-thorough", "-exhaustive")}
        rows.append({"material": material, "ours_run": ours["run_id"], "ours_bpp": ours["bpp"], "a": a, "b": b, "c": c, "same_mix": mix,
                     "same_mix_bpp": chain_bpp(mix), "equal_quality": {"mix": d_eq["mix"], "bpp": d_eq["bpp"], "direct_q": d_eq["q"],
                                                                      "transcode_q": at_eq["q"], "transcode_mix": at_eq["mix"]},
                     "trade": trade, "least_runtime_cost": least, "effort_mix": r_mix, "effort": effort,
                     "records": {e: rec("ours", e)["run_id"] for e in ("-fastest", "-fast", "-thorough", "-exhaustive")},
                     "decode_seconds_pytorch_cpu": rec("ours", "-thorough")["decode_seconds_pytorch_cpu"]})
    out = ["# Decode on load: our chain file decoded once, then re-encoded to ASTC, 2048, eight materials", "",
           "Ours: the headline chain files (decay 2, seed 0, 64,64 decoder, %.2f bpp for the whole chain). All-channel PSNR against the uncompressed reference." % rows[0]["ours_bpp"],
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. Chain bpp = all bits of all levels / texels of level 0.",
           "(a) ours decoded directly. (b) ours decoded, then ASTC: the transcode. (c) ASTC from the original.", "",
           "## Part 1. At the ASTC mix of equal chain memory (astcenc -thorough on both sides)", "",
           "| material | ASTC mix: color normal packed (chain bpp) | level 0: (a) ours (run) | (b) transcode | (c) direct ASTC | (b) minus (c) | (b) minus (c) on levels 1 to 5 | transcode records: thorough, exhaustive |",
           "|" + "---|" * 8]
    for r in rows:
        far = [r["b"][k] - r["c"][k] for k in range(1, LEVELS)]
        out.append("| %s | %s (%.2f) | %.2f (%s) | %.2f | %.2f | %+.2f | %+.2f to %+.2f | %s, %s |" % (
            r["material"], " ".join(r["same_mix"]), r["same_mix_bpp"], r["a"][0], r["ours_run"], r["b"][0], r["c"][0], r["b"][0] - r["c"][0],
            min(far), max(far), r["records"]["-thorough"], r["records"]["-exhaustive"]))
    loss = [r["b"][0] - r["c"][0] for r in rows]
    out += ["", "Level 0, transcode against direct ASTC at the same mix: %+.2f to %+.2f dB, median %+.2f." % (min(loss), max(loss), med(loss)), "",
            "## Part 2. The trade (astcenc -exhaustive on both sides, all 216 mixes)", "",
            "First: the direct ASTC mix that matches our level 0, and the best transcode that fits in the same runtime memory.", "",
            "| material | direct ASTC matching ours: mix (chain bpp), dB | best transcode within that memory: dB | transcode below ours |",
            "|" + "---|" * 4]
    for r in rows:
        e = r["equal_quality"]
        out.append("| %s | %s (%.2f), %.2f | %.2f | %.2f |" % (r["material"], " ".join(e["mix"]), e["bpp"], e["direct_q"], e["transcode_q"],
                                                          r["a"][0] - e["transcode_q"]))
    drop = [r["a"][0] - r["equal_quality"]["transcode_q"] for r in rows]
    out += ["", "Transcode below ours at the runtime memory of the matching direct ASTC: %.2f to %.2f dB, median %.2f." % (min(drop), max(drop), med(drop)), "",
            "Then: a game ships direct ASTC mix D, one of ASTC's efficient mixes. The transcode replaces it if some runtime mix R reaches D's level-0 quality.",
            "Download ratio = chain bpp of D / ours. Runtime cost = chain bpp of R / chain bpp of D. Best download ratio for each cap on the runtime cost:", "",
            "| material | " + " | ".join("runtime cost at most %.2fx: download ratio (final quality below ours)" % cap for cap in CAPS) + " |",
            "|" + "---|" * (1 + len(CAPS))]
    for r in rows:
        cells = []
        for cap in CAPS:
            t = r["trade"][str(cap)]
            cells.append("none" if t is None else "%.2fx at %.2fx (%.2f dB)" % (t["download_ratio"], t["runtime_cost"], t["below_ours_db"]))
        out.append("| %s | %s |" % (r["material"], " | ".join(cells)))
    out.append("")
    for cap in CAPS:
        v = [r["trade"][str(cap)]["download_ratio"] if r["trade"][str(cap)] else 0.0 for r in rows]
        out.append("Runtime cost at most %.2fx: download ratio %.2fx to %.2fx, median %.2fx%s." % (
            cap, min(v), max(v), med(v), " (0.00x = no mix qualifies)" if min(v) == 0 else ""))
    out += ["", "For comparison, our file decoded directly: download ratio and runtime memory ratio %.2fx to %.2fx, median %.2fx (the headline, seed 0), but it needs our decoder at run time." % (
                min(r["equal_quality"]["bpp"] / r["ours_bpp"] for r in rows), max(r["equal_quality"]["bpp"] / r["ours_bpp"] for r in rows),
                med([r["equal_quality"]["bpp"] / r["ours_bpp"] for r in rows])), "",
            "## Part 3. Encoder effort at load time (the runtime mix of the 1.5x trade; levels 0 to 5, three textures)", "",
            "Seconds are astcenc on this laptop's CPU, all cores, including starting the process and reading a PNG. -fastest and -fast were timed again on an idle machine (the later records); -thorough and -exhaustive were timed while another job was running.", "",
            "| material | runtime mix | level 0 dB: -fastest, -fast, -thorough, -exhaustive | encode seconds: -fastest, -fast, -thorough, -exhaustive |",
            "|" + "---|" * 4]
    order = ("-fastest", "-fast", "-thorough", "-exhaustive")
    for r in rows:
        out.append("| %s | %s | %s | %s |" % (r["material"], " ".join(r["effort_mix"]), ", ".join("%.2f" % r["effort"][e]["q"] for e in order),
                                              ", ".join("%.1f" % r["effort"][e]["seconds"] for e in order)))
    dec = [r["decode_seconds_pytorch_cpu"] for r in rows]
    best_cost = [r["least_runtime_cost"] for r in rows]
    out += ["", "Decoding levels 0 to 5 before the encode: %.1f to %.1f s in PyTorch on the CPU (median %.1f s). In the shader the same 5.6 million texels take about 18 ms with the 64,64 decoder (3.2 ns per texel, r1431), so the ASTC encode is the load-time cost, not our decode." % (
        min(dec), max(dec), med(dec)),
            "Smallest runtime cost at which the transcode replaces any efficient direct mix: %s. It is never below 1.00x: the transcode cannot use less runtime memory than direct ASTC of the same quality." % (
                ", ".join("%.2fx" % c if c else "none" for c in best_cost))]
    lost = [r["effort"]["-exhaustive"]["q"] - r["effort"]["-fastest"]["q"] for r in rows]
    out += ["", "-fastest against -exhaustive at load time: %.2f to %.2f dB lower, median %.2f. Median encode time: %s s." % (
        min(lost), max(lost), med(lost), ", ".join("%.1f" % med([r["effort"][e]["seconds"] for r in rows]) for e in order))]
    open("results/figures/decode_on_load_table.md", "w").write("\n".join(out) + "\n")
    json.dump(rows, open("results/decode_on_load_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
