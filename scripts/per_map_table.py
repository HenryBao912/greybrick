"""Per-map PSNR at three matched bitrates, as Markdown. Writes results/figures/per_map_table.md.

Rows are picked by run name. A missing run is skipped, so the table can be rebuilt as runs finish.
At every rate the ASTC row is the frontier point at or just above our bpp: we never get more bits.
"""
import json

H2, S2, H4 = ("hutong_wall", 2048), ("standin_bricks", 2048), ("hutong_wall_4k", 4096)
NOTE = {H2: "downsampled from an 8K source", S2: "control, 2K file as shipped", H4: "downsampled from an 8K source"}
# (material, resolution) -> list of rates -> list of (label, run name)
TABLE = {
    H2: [[("ASTC", "astc_12x12"), ("A 64,64", "p5_Aquality_hutong2k_c5"), ("A 16,16", "p5_Amobile_hutong2k_c5"),
          ("B", "p5_B_hutong2k_t1_4x4")],
         [("ASTC", "astc_c10x10_n8x8_p12x12"), ("A 64,64", "p5_Aquality_hutong2k_c8"),
          ("A 16,16", "p5_Amobile_hutong2k_c8"), ("B", "p5_B_hutong2k_t2_4x4")],
         [("ASTC", "astc_c10x10_n6x6_p10x10"), ("A 64,64", "p5_Aquality_hutong2k_c12"),
          ("A 16,16", "p5_Amobile_hutong2k_c12"), ("B", "p5_B_hutong2k_t3_4x4")]],
    S2: [[("ASTC", "astc_12x12"), ("A 64,64", "p5_Aquality_standin2k_c5"), ("B", "p5_B_standin2k_t1_4x4")],
         [("ASTC", "astc_c10x10_n8x8_p12x12"), ("A 64,64", "p5_Aquality_standin2k_c8"),
          ("A 16,16", "p5_Amobile_standin2k_c8"), ("B", "p5_B_standin2k_t2_4x4")],
         [("ASTC", "astc_c10x10_n6x6_p10x10"), ("A 64,64", "p5_Aquality_standin2k_c12")]],
    H4: [[("ASTC", "astc_12x12"), ("A 64,64", "p5_Aquality_hutong4k_c5")],
         [("ASTC", "astc_c10x10_n8x8_p12x12"), ("A 64,64", "p5_Aquality_hutong4k_c8"),
          ("B", "p5_B_hutong4k_t2_4x4")]],
}
HEAD = "| method | run | bpp | all | color | normal | roughness | AO | normal angle (deg) | multiply-adds per texel |"


def main():
    rows = {}
    for line in open("results/runs.jsonl"):
        r = json.loads(line)
        rows[(r["material"], r["resolution"], r["name"])] = r  # last row wins on a rerun
    out = ["# Per-map PSNR at matched bitrates (dB, 8-bit values, mip 0 only)", ""]
    for (material, res), rates in TABLE.items():
        out += [f"## {material} {res}x{res} ({NOTE[(material, res)]})", "", HEAD, "|" + "---|" * 10]
        for rate in rates:
            for label, name in rate:
                r = rows.get((material, res, name))
                if r is None:
                    continue
                madds = r.get("mlp_madds")
                out.append("| %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s |" % (
                    label, r["run_id"], r["bpp"], r["psnr_all"], r["psnr_color"], r["psnr_normal"],
                    r["psnr_roughness"], r["psnr_ao"], r["normal_angle_deg"], madds if madds else "hardware"))
            out.append("| | | | | | | | | | |")
        out.append("")
    open("results/figures/per_map_table.md", "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
