"""P13.4: crops and error maps, ours against ASTC at equal chain memory. Presentation only, no new numbers.

Usage: scripts/make_crops.py [MATERIAL_KEY ...]     default: all eight (hutong2k, tiles101, ..., standin2k)
Ours = out/p12_6_chain_<key>_d4 (the headline chain recipe, 4.57 chain bpp). ASTC = the chain of equal memory
from results/mip_report.json (4.63 chain bpp), decoded by astcenc. Crops are the CENTRE of each level, fixed in advance.
Writes results/figures/crops_<material>.png      level 0: color, normal, roughness, AO; reference, ours, ASTC, two error maps
       results/figures/crops_mips_<material>.png  color on levels 0 to 4, and the error over all 8 channels
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import metrics, mip_container  # noqa: E402
from ntc.astc import astc_material  # noqa: E402
from ntc.data import SLICES, load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402

KEYS = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054",
        "woodfloor051": "acg_woodfloor051", "fabric061": "acg_fabric061", "rock035": "acg_rock035",
        "bark012": "acg_bark012", "standin2k": "standin_bricks"}
CROP, ERR_MAX = 256, 24.0
MAPS = [("color", SLICES["color"]), ("normal", SLICES["normal"]), ("roughness", slice(6, 7)), ("AO", slice(7, 8))]


def centre(img, n):
    h, w = img.shape[:2]
    n = min(n, h)
    return img[(h - n) // 2:(h + n) // 2, (w - n) // 2:(w + n) // 2]


def show(ax, img, title):
    if img.shape[-1] == 1:
        ax.imshow(img[..., 0], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def show_error(ax, a, b, title):
    err = np.abs(a.astype(np.float64) - b.astype(np.float64)).mean(axis=-1)
    ax.imshow(err, cmap="magma", vmin=0, vmax=ERR_MAX, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    runs = {r["run_id"]: r for r in map(json.loads, open("results/runs.jsonl"))}
    same = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}
    for key in sys.argv[1:] or list(KEYS):
        folder = "out/p12_6_chain_%s_d4" % key
        cfg = json.load(open(os.path.join(folder, "header.json")))["cfg"]
        tag = material_tag(cfg["material"])
        ref = build_mips(load_material(cfg["material"], cfg.get("size"))[0])
        model = mip_container.load(folder)
        astc_run = runs[same[tag]]
        ours = [model.decode_level(k) for k in range(5)]
        astc = [astc_material(ref[k], astc_run["config"]["blocks"], "runs_cache/crops_astc_%s/level%d" % (tag, k))[0] for k in range(5)]
        ours_run = [r for r in runs.values() if r["name"] == "p12_6_chain_%s_d4" % key][-1]
        note = "ours %.2f chain bpp (%s), ASTC %.2f chain bpp (%s; blocks %s)" % (
            ours_run["bpp"], ours_run["run_id"], astc_run["bpp"], astc_run["run_id"],
            ", ".join("%s %s" % kv for kv in astc_run["config"]["blocks"].items()))
        # Figure 1: level 0, the four maps.
        fig, axes = plt.subplots(4, 5, figsize=(13, 10.6))
        for row, (name, sl) in zip(axes, MAPS):
            r, o, a = (centre(x[0][..., sl], CROP) for x in (ref, ours, astc))
            po, pa = (metrics.psnr(ref[0][..., sl], x[0][..., sl]) for x in (ours, astc))
            show(row[0], r, "%s, reference" % name)
            show(row[1], o, "ours, %.2f dB on the whole level" % po)
            show(row[2], a, "ASTC, %.2f dB" % pa)
            show_error(row[3], r, o, "error, ours")
            show_error(row[4], r, a, "error, ASTC (same scale)")
        fig.suptitle("%s, 2048, level 0 of the full chain, centre %dx%d crop.\n%s. Error: white = %d/255 or more." % (
            tag, CROP, CROP, note, ERR_MAX), fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig("results/figures/crops_%s.png" % tag, dpi=100)
        plt.close(fig)
        # Figure 2: color on mip levels 0 to 4, error over all 8 channels.
        fig, axes = plt.subplots(5, 5, figsize=(11, 11.6))
        for k, row in enumerate(axes):
            r, o, a = (centre(x[k], 128) for x in (ref, ours, astc))
            po, pa = (metrics.evaluate(ref[k], x[k])["psnr_all"] for x in (ours, astc))
            show(row[0], r[..., :3], "level %d (%d), color, reference" % (k, ref[k].shape[0]))
            show(row[1], o[..., :3], "ours, all channels %.2f dB" % po)
            show(row[2], a[..., :3], "ASTC, all channels %.2f dB" % pa)
            show_error(row[3], r, o, "error over 8 channels, ours")
            show_error(row[4], r, a, "error, ASTC (same scale)")
        fig.suptitle("%s, mip levels 0 to 4 of the full chain, centre 128x128 crop of each level.\n%s." % (tag, note),
                     fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig("results/figures/crops_mips_%s.png" % tag, dpi=100)
        plt.close(fig)
        print("wrote results/figures/crops_%s.png and crops_mips_%s.png" % (tag, tag), flush=True)


if __name__ == "__main__":
    main()
