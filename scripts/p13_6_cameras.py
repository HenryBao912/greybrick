"""P13.6: the filtered plane view from three cameras, decay 4 and decay 2, eight materials (seed-0 files of P12.6). CPU only.

Usage: scripts/p13_6_cameras.py render    the two new cameras (steep, grazing) for the 16 folders
       scripts/p13_6_cameras.py table     write results/figures/cameras_table.md and results/cameras_report.json
Cameras (scripts/render_plane_trilinear.py): default = 25 degrees down, steep = 60 degrees down,
grazing = 10 degrees down with the texture twice as dense. All fixed before any render.
"""
import json
import os
import subprocess
import sys

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
CAMERAS = ["steep", "", "grazing"]


def main():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}
    if sys.argv[1] == "render":
        for camera in ("steep", "grazing"):
            for decay in (4, 2):
                for key, material in KEYS.items():
                    subprocess.run([sys.executable, "scripts/render_plane_trilinear.py", "out/p12_6_chain_%s_d%d" % (key, decay),
                                    same[material]], check=True, env={**os.environ, "CAMERA": camera})
        return
    last = lambda name: ([r for r in runs if r["name"] == name] or [None])[-1]  # noqa: E731
    med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
    rows = []
    for key, material in KEYS.items():
        row = {"material": material}
        for camera in CAMERAS:
            for decay in (4, 2):
                view = last("p12_3_plane_trilinear_p12_6_chain_%s_d%d%s" % (key, decay, "_" + camera if camera else ""))
                if not view:
                    break
                pol = view["policies"]
                astc = [v for k, v in pol.items() if k.startswith("astc")][0]["psnr_all"]
                row["%s_d%d" % (camera or "default", decay)] = {"run": view["run_id"], "ours": pol["big"]["psnr_all"], "astc": astc,
                                                              "gain": pol["big"]["psnr_all"] - astc, "level_share": view.get("level_share")}
        if len(row) == 7:
            rows.append(row)
    out = ["# The filtered plane view from three cameras: our chain over the ASTC chain of equal memory, 2048, eight materials", "",
           "One 64,64 decoder, 4.57 chain bpp, seed 0, trilinear filtering, all-channel PSNR against the same view of the reference.",
           "Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. ASTC: -thorough.", "",
           "| material | steep (60 degrees down): decay 4, decay 2 dB over ASTC | default (25 degrees): decay 4, decay 2 | grazing (10 degrees): decay 4, decay 2 |",
           "|---|---|---|---|"]
    for r in rows:
        out.append("| %s | %s |" % (r["material"], " | ".join("%+.2f (%s), %+.2f (%s)" % (
            r[c + "_d4"]["gain"], r[c + "_d4"]["run"], r[c + "_d2"]["gain"], r[c + "_d2"]["run"]) for c in ("steep", "default", "grazing"))))
    if rows:
        out.append("")
        for c in ("steep", "default", "grazing"):
            g4, g2 = [r[c + "_d4"]["gain"] for r in rows], [r[c + "_d2"]["gain"] for r in rows]
            d = [r[c + "_d2"]["ours"] - r[c + "_d4"]["ours"] for r in rows]
            share = rows[0][c + "_d4"]["level_share"]
            out.append("%s camera: decay 4 over ASTC %+.2f to %+.2f dB, median %+.2f; decay 2 over ASTC %+.2f to %+.2f dB, median %+.2f; decay 2 minus decay 4: %+.2f to %+.2f dB, median %+.2f.%s" % (
                c, min(g4), max(g4), med(g4), min(g2), max(g2), med(g2), min(d), max(d), med(d),
                " Lower filter level of the plane pixels, levels 0 to 5: %s." % ", ".join("%.0f%%" % (100 * s) for s in share[:6]) if share else ""))
    open("results/figures/cameras_table.md", "w").write("\n".join(out) + "\n")
    json.dump(rows, open("results/cameras_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
