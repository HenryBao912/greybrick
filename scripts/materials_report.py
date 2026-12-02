"""All materials at 2048 at one rate: codec A against the ASTC frontier, next to the redundancy predictor.

Usage: scripts/materials_report.py [CHANNELS]   8 = about 4 bpp (default), 5 = about 2.5 bpp

Rules, the same for every material:
  ASTC at equal bits    = the best ASTC row with bpp <= 4.2 (2.7 at the low rate), so ASTC gets a few % more bits than we do
  ASTC at equal quality = the cheapest real ASTC row whose PSNR is at least ours (no interpolation)
  predictor             = mean "detail" R squared over the four maps (results/map_correlation.json)
Writes results/figures/materials_table.md, results/materials_report.json, results/figures/gain_vs_redundancy.png
(with the suffix _c5 at the low rate).
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

CH = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ASTC_LIMIT, RATE, SUFFIX = {8: (4.2, "about 4 bpp", ""), 5: (2.7, "about 2.5 bpp", "_c5")}[CH]
OURS = {"hutong_wall": "p5_Aquality_hutong2k_c%d" % CH, "standin_bricks": "p5_Aquality_standin2k_c%d" % CH}
EXTRA = ["woodfloor051", "rock035", "ground054", "tiles101", "bark012", "fabric061"]
OURS.update({"acg_" + n: "p9_Aquality_%s_c%d" % (n, CH) for n in EXTRA})
MOBILE = {"hutong_wall": "p5_Amobile_hutong2k_c%d" % CH, "standin_bricks": "p5_Amobile_standin2k_c%d" % CH}
MOBILE.update({"acg_" + n: "p9_Amobile_%s_c%d" % (n, CH) for n in EXTRA})


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0] * len(values)
    for rank, i in enumerate(order):
        r[i] = rank
    return r


def spearman(a, b):
    """Rank correlation: +1 = same order, 0 = unrelated, -1 = opposite order. No ties handled (none expected)."""
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return 1.0 - 6.0 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    corr = json.load(open("results/map_correlation.json"))
    rows = []
    for material, name in OURS.items():
        mine = [r for r in runs if r["name"] == name and r["material"] == material]
        astc = [r for r in runs if r["method"] == "astc" and r["material"] == material and r["resolution"] == 2048]
        if not mine or not astc:
            continue
        ours = mine[-1]
        same_bits = max((r for r in astc if r["bpp"] <= ASTC_LIMIT), key=lambda r: r["psnr_all"])
        enough = sorted((r for r in astc if r["psnr_all"] >= ours["psnr_all"]), key=lambda r: r["bpp"])
        # Same comparison under 4-tap filtering. Early ASTC rows lack the field; their reruns are named astc_filtered_ref_*.
        twin = ("astc_filtered_ref_" + same_bits["name"][5:]).replace("ref_12x12", "ref_c12x12_n12x12_p12x12")
        filt = [r for r in astc if r["name"] in (same_bits["name"], twin) and r.get("filtered_4tap_psnr")]
        c = corr[material + "_2048"]
        small = [r for r in runs if r["name"] == MOBILE[material] and r["material"] == material]
        rows.append({
            "material": material, "predictor": sum(v for k, v in c.items() if k.startswith("detail")) / 4.0,
            "ours": ours["run_id"], "ours_bpp": ours["bpp"], "ours_psnr": ours["psnr_all"],
            "astc": same_bits["run_id"], "astc_bpp": same_bits["bpp"], "astc_psnr": same_bits["psnr_all"],
            "gain_db": ours["psnr_all"] - same_bits["psnr_all"],
            "gain_4tap_db": ours["filtered_4tap_psnr"] - filt[-1]["filtered_4tap_psnr"] if filt else None,
            "astc_equal_quality": enough[0]["run_id"] if enough else None,
            "astc_equal_quality_bpp": enough[0]["bpp"] if enough else None,
            "memory_ratio": enough[0]["bpp"] / ours["bpp"] if enough else None,
            "mobile": small[-1]["run_id"] if small else None,
            "mobile_gain_db": small[-1]["psnr_all"] - same_bits["psnr_all"] if small else None,
        })
    rows.sort(key=lambda r: -r["predictor"])
    rho = spearman([r["predictor"] for r in rows], [r["gain_db"] for r in rows]) if len(rows) > 2 else None
    out = ["# Codec A (MLP 64,64) against the ASTC frontier, 2048, %s, mip 0 only" % RATE, "",
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.", "",
           "| material | redundancy predictor | ours dB (bpp, run) | ASTC dB (bpp, run) | gain dB | gain under 4-tap filtering dB | ASTC bpp for our quality (run) | memory ratio | MLP 16,16 gain dB (run) |",
           "|" + "---|" * 9]
    for r in rows:
        eq = "%.2f (%s)" % (r["astc_equal_quality_bpp"], r["astc_equal_quality"]) if r["memory_ratio"] else "above 9.5"
        ratio = "%.2fx" % r["memory_ratio"] if r["memory_ratio"] else ""
        mob = "%+.2f (%s)" % (r["mobile_gain_db"], r["mobile"]) if r["mobile"] else "not run"
        tap = "%+.2f" % r["gain_4tap_db"] if r["gain_4tap_db"] is not None else ""
        out.append("| %s | %.2f | %.2f (%.2f, %s) | %.2f (%.2f, %s) | %+.2f | %s | %s | %s | %s |" % (
            r["material"], r["predictor"], r["ours_psnr"], r["ours_bpp"], r["ours"], r["astc_psnr"], r["astc_bpp"],
            r["astc"], r["gain_db"], tap, eq, ratio, mob))
    gains = sorted(r["gain_db"] for r in rows)
    ratios = sorted(r["memory_ratio"] for r in rows if r["memory_ratio"])
    med = lambda v: (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2.0  # noqa: E731
    out += ["", "Gain: %.2f to %.2f dB, median %.2f. Memory ratio at equal quality: %.2fx to %.2fx, median %.2fx." % (
        gains[0], gains[-1], med(gains), ratios[0], ratios[-1], med(ratios))]
    if rho is not None:
        out += ["", "Rank correlation (Spearman) between the predictor and the gain, %d materials: %.2f" % (len(rows), rho)]
    open("results/figures/materials_table%s.md" % SUFFIX, "w").write("\n".join(out) + "\n")
    json.dump({"rows": rows, "spearman": rho}, open("results/materials_report%s.json" % SUFFIX, "w"), indent=1)
    print("\n".join(out))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter([r["predictor"] for r in rows], [r["gain_db"] for r in rows], s=45, color="#2a6fdb", zorder=3)
    for r in rows:
        ax.annotate(r["material"].replace("acg_", ""), (r["predictor"], r["gain_db"]), fontsize=8,
                    xytext=(5, 4), textcoords="offset points")
    ax.axhline(0, color="#6b6b6b", linewidth=1)
    ax.set_xlabel("how much the maps repeat each other (mean detail R squared, straight-line fit)")
    ax.set_ylabel("codec A gain over the ASTC frontier (dB)")
    ax.set_title("2048, %s, mip 0 only: gain against map redundancy" % RATE, fontsize=10, loc="left")
    ax.grid(color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    fig.savefig("results/figures/gain_vs_redundancy%s.png" % SUFFIX, dpi=150)


if __name__ == "__main__":
    main()
