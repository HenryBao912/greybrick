"""P15.2: the table for quad-shared filtering (scripts/render_plane_quad.py), eight materials, four cameras.

Usage: scripts/quad_report.py
Rows per material for the default camera, then the summary over cameras. Every number is all-channel PSNR of the
rendered plane view. Two targets: the trilinear view of the uncompressed reference, and the supersampled ("ideal") view.
ASTC is the -thorough chain of equal memory with hardware trilinear filtering. Stochastic filtering (P14.3) is shown
for comparison where it was measured (default camera, trilinear target).
Writes results/figures/quad_filter_table.md and results/quad_filter_report.json.
"""
import json

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054", "woodfloor051": "acg_woodfloor051",
        "fabric061": "acg_fabric061", "rock035": "acg_rock035", "bark012": "acg_bark012", "standin2k": "standin_bricks"}
CAMERAS = ("default", "steep", "grazing", "close")
MODES = (("full trilinear, 8 decodes", None), ("two blocks, 2 decodes", "two"), ("one block, 1 decode", "near"), ("greedy, 1 decode", "greedy"),
         ("point sampling, 1 decode, nothing shared", "point"))
med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    last = lambda name: ([r for r in runs if r["name"] == name] or [None])[-1]  # noqa: E731
    get = lambda r, rule, chain, target: (r["full_trilinear"] if rule is None else r["rules"][rule])[chain][target]  # noqa: E731
    one = {key: {cam: last("p15_2_quad_p12_6_chain_%s_d2_%s" % (key, cam)) for cam in CAMERAS} for key in KEYS}
    two = {key: {cam: last("p15_2_quad_%s_Amip2c32_d2_4.57bpp_%s" % (material, cam)) for cam in CAMERAS} for key, material in KEYS.items()}
    out = ["# Quad-shared filtering: one or two decodes per pixel, a single frame, nothing random, 2048, full chain (decay 2)", "",
           "A 2x2 pixel quad decodes one 2x2 block of texels (one texel per pixel) and shares it through dfdx / dfdy; each pixel blends the block.",
           "\"Two blocks\" does this on both mip levels and blends them. \"Greedy\" picks the four most useful texels of the quad (Python only).",
           "All-channel PSNR of the rendered ground plane, 1280x720. Hutong wall: downsampled from an 8K source; others: ambientCG 2K files as shipped.",
           "Our 64,64 decoder, the headline chain files (seed 0). ASTC: -thorough, the chain of equal memory, hardware trilinear.", "",
           "## Default camera, against the trilinear view of the reference", "",
           "| material | ASTC, hardware trilinear | ours, full trilinear (8 decodes) | two blocks (2) | one block (1) (run) | greedy (1) | point sampling (1) | stochastic, 1 frame; 8 frames | the uncompressed reference through one block; two blocks |",
           "|" + "---|" * 9]
    for key, material in KEYS.items():
        r = one[key]["default"]
        st = last("p14_3_stochastic_seq_p12_6_chain_%s_d2" % key)["psnr_all_by_frames"]["big"]
        out.append("| %s | %.2f | %.2f | %.2f | %.2f (%s) | %.2f | %.2f | %.2f; %.2f | %.2f; %.2f |" % (
            material, r["astc_hardware_trilinear"]["trilinear"], get(r, None, "big", "trilinear"), get(r, "two", "big", "trilinear"),
            get(r, "near", "big", "trilinear"), r["run_id"], get(r, "greedy", "big", "trilinear"), get(r, "point", "big", "trilinear"),
            st["1"], st["8"], get(r, "near", "reference", "trilinear"), get(r, "two", "reference", "trilinear")))
    summary = {}
    for title, target in (("the trilinear view of the reference", "trilinear"), ("the supersampled (ideal) view", "ideal")):
        out += ["", "## Over ASTC with hardware trilinear, eight materials, against %s" % title, "",
                "Each cell: range, median, and on how many materials of eight we are above ASTC.", "",
                "| mode (64,64 decoder) | " + " | ".join("%s camera" % c for c in CAMERAS) + " |", "|" + "---|" * (1 + len(CAMERAS))]
        for label, rule in MODES:
            cells = []
            for cam in CAMERAS:
                g = [get(one[k][cam], rule, "big", target) - one[k][cam]["astc_hardware_trilinear"][target] for k in KEYS]
                summary["%s|%s|%s" % (label, cam, target)] = {"min": min(g), "max": max(g), "median": med(g), "above": sum(v > 0 for v in g)}
                cells.append("%+.2f to %+.2f, %+.2f, %d of 8" % (min(g), max(g), med(g), sum(v > 0 for v in g)))
            out.append("| %s | %s |" % (label, " | ".join(cells)))
        if all(two[k][c] for k in KEYS for c in CAMERAS):
            for label, rule in MODES[:3]:
                cells = []
                for cam in CAMERAS:
                    g = [get(two[k][cam], rule, "small", target) - two[k][cam]["astc_hardware_trilinear"][target] for k in KEYS]
                    summary["32,32 %s|%s|%s" % (label, cam, target)] = {"min": min(g), "max": max(g), "median": med(g), "above": sum(v > 0 for v in g)}
                    cells.append("%+.2f to %+.2f, %+.2f, %d of 8" % (min(g), max(g), med(g), sum(v > 0 for v in g)))
                out.append("| 32,32 decoder of the two-decoder file: %s | %s |" % (label, " | ".join(cells)))
    out += ["", "## How far each mode is below our own full trilinear (64,64 decoder, trilinear target)", "",
            "| mode | " + " | ".join("%s camera" % c for c in CAMERAS) + " |", "|" + "---|" * (1 + len(CAMERAS))]
    for label, rule in MODES[1:]:
        cells = []
        for cam in CAMERAS:
            g = [get(one[k][cam], None, "big", "trilinear") - get(one[k][cam], rule, "big", "trilinear") for k in KEYS]
            cells.append("%.2f to %.2f dB, median %.2f" % (min(g), max(g), med(g)))
        out.append("| %s | %s |" % (label, " | ".join(cells)))
    share = [one[k]["close"]["magnified_share"] for k in KEYS]
    out += ["", "Share of magnified pixels (a texel wider than a pixel): default %.0f%%, steep %.0f%%, grazing %.0f%%, close %.0f%%." % tuple(
        100 * one["hutong2k"][c]["magnified_share"] for c in CAMERAS),
            "Runs: 64,64 decoder %s to %s; two-decoder files %s." % (
                min(one[k][c]["run_id"] for k in KEYS for c in CAMERAS), max(one[k][c]["run_id"] for k in KEYS for c in CAMERAS),
                "%s to %s" % (min(two[k][c]["run_id"] for k in KEYS for c in CAMERAS), max(two[k][c]["run_id"] for k in KEYS for c in CAMERAS))
                if all(two[k][c] for k in KEYS for c in CAMERAS) else "not run")]
    assert len(share) == 8
    open("results/figures/quad_filter_table.md", "w").write("\n".join(out) + "\n")
    json.dump(summary, open("results/quad_filter_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
