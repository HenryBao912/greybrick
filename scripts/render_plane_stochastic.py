"""P14.3: stochastic filtering (随机过滤) in the plane view: ONE texel per pixel per frame in place of a trilinear lookup.

Usage: scripts/render_plane_stochastic.py FOLDER [FOLDER ...]     chain folders (one or two decoders)
       scripts/render_plane_stochastic.py table                  write results/figures/stochastic_table.md
Per pixel and per frame: pick one of the two nearest mip levels with probability equal to its trilinear weight, then
one of the 4 texels of the bilinear footprint with probability equal to its weight, and read (for us: decode) only
that texel. The expected value is exactly the trilinear sample. One frame is noisy; N frames are averaged the way a
temporal filter would (independent frames: the ideal case). Everything is compared with the TRILINEAR view of the
reference, the same target as scripts/render_plane_trilinear.py. Same camera (default). The cost is one decode per pixel.
The same random choices are used for the reference and for every decoder, frame by frame.
SEQ=1 in the environment (P14.3b): the three random numbers of a pixel follow a low-discrepancy sequence over frames
(a fixed random offset per pixel plus n times the R3 constants), so the choices of a pixel spread out over frames.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ntc import mip_container  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import log_run  # noqa: E402
from render_plane import plane_lookup, psnr  # noqa: E402
from render_plane_trilinear import trilinear  # noqa: E402

FRAMES = (1, 2, 4, 8, 16, 32)


SEQ = os.environ.get("SEQ") == "1"
R3 = (0.8191725133961645, 0.6710436067037893, 0.5497004779019703)   # 1/g, 1/g^2, 1/g^3 with g^4 = g + 1


def choose(u, v, lod, n_levels, size, r):
    """The texel of each pixel for one frame from three uniform numbers per pixel r[0], r[1], r[2]: (level, x, y)."""
    lod = np.clip(lod, 0, n_levels - 1)
    lo = np.floor(lod).astype(np.int64)
    level = np.minimum(lo + (r[0] < lod - lo), n_levels - 1)                       # upper level with probability = its weight
    fx, fy = u / 2.0 ** level - 0.5, v / 2.0 ** level - 0.5
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    s = size >> level
    x = (x0 + (r[1] < fx - x0)) % s                                                # right texel with probability = its weight
    y = (y0 + (r[2] < fy - y0)) % s
    return level, x, y


def fetch(mips, level, x, y):
    out = np.zeros(level.shape + (8,), np.float64)
    for k in np.unique(level):
        m = level == k
        out[m] = mips[k][y[m], x[m]]
    return out


def render(folder):
    cfg = json.load(open(os.path.join(folder, "header.json")))["cfg"]
    ref = build_mips(load_material(cfg["material"], cfg.get("size"))[0])
    model = mip_container.load(folder)
    chains = {"reference": ref, "big": [model.decode_level(k) for k in range(len(ref))]}
    if model.aux is not None:
        model.use_aux = True
        chains["small"] = [model.decode_level(k) for k in range(len(ref))]
    u, v, lod, hit = plane_lookup(ref[0].shape[0], 4.0)
    target = trilinear(ref, u, v, lod)[0]                                           # what a filtered lookup should return
    rng = np.random.default_rng(0)
    sums = {name: np.zeros(u.shape + (8,)) for name in chains}
    curves = {name: {} for name in chains}
    offset = rng.random((3,) + u.shape)                                             # SEQ: one fixed offset per pixel
    for frame in range(1, max(FRAMES) + 1):
        r = [(offset[i] + frame * R3[i]) % 1.0 for i in range(3)] if SEQ else rng.random((3,) + u.shape)
        level, x, y = choose(u, v, lod, len(ref), ref[0].shape[0], r)
        for name, chain in chains.items():
            sums[name] += fetch(chain, level, x, y)
            if frame in FRAMES:
                curves[name][str(frame)] = psnr(target, sums[name] / frame, hit)
    tag = os.path.basename(os.path.normpath(folder))
    rec = {"method": "ours", "codec": "A-mip", "name": "p14_3_stochastic_" + ("seq_" if SEQ else "") + tag, "sampling": "R3 sequence per pixel" if SEQ else "independent random", "material": material_tag(cfg["material"]),
           "resolution": ref[0].shape[0], "mip": "rendered plane, stochastic filtering, one lookup per pixel per frame, N frames averaged",
           "folder": folder, "frames": list(FRAMES), "psnr_all_by_frames": curves,
           "trilinear_psnr_all": {name: psnr(target, trilinear(chain, u, v, lod)[0], hit) for name, chain in chains.items() if name != "reference"},
           "hidden": {"big": cfg["hidden"][0], "small": (cfg.get("aux_hidden") or [None])[0]}}
    rec["run_id"] = log_run(rec)
    print(rec["run_id"], tag)
    for name, c in curves.items():
        print("  %-9s %s%s" % (name, "  ".join("N=%s %.2f" % kv for kv in c.items()),
                               "   trilinear %.2f" % rec["trilinear_psnr_all"][name] if name != "reference" else ""), flush=True)


def table():
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    last = lambda name: ([r for r in runs if r["name"] == name] or [None])[-1]  # noqa: E731
    keys = {"hutong2k": "hutong_wall", "tiles101": "acg_tiles101", "ground054": "acg_ground054", "woodfloor051": "acg_woodfloor051",
            "fabric061": "acg_fabric061", "rock035": "acg_rock035", "bark012": "acg_bark012", "standin2k": "standin_bricks"}
    out = ["# Stochastic filtering in the plane view: one decode per pixel per frame, N frames averaged, 2048, full chain (decay 2)", "",
           "All-channel PSNR against the trilinear view of the reference. Hutong wall: downsampled from an 8K source; others: ambientCG 2K files as shipped.",
           "Our 64,64 decoder, the headline chain files (seed 0). ASTC: hardware trilinear, -thorough, the chain of equal memory.",
           "\"Reference, N=1\" is the same random sampling applied to the uncompressed texture: the noise of the sampling alone.", "",
           "Sampling: a low-discrepancy sequence per pixel (R3). The last column is plain independent random sampling.", "",
           "| material | ours, N = 1, 2, 4, 8, 16, 32 frames (run) | ours with full trilinear (8 decodes) | ASTC with hardware trilinear | frames needed to pass ASTC | uncompressed reference, N = 1, 16 | ours with independent random sampling, N = 8, 16 (run) |",
           "|" + "---|" * 7]
    slim = []
    for key, material in keys.items():
        r, view = last("p14_3_stochastic_seq_p12_6_chain_%s_d2" % key), last("p12_3_plane_trilinear_p12_6_chain_%s_d2" % key)
        plain = last("p14_3_stochastic_p12_6_chain_%s_d2" % key)                    # independent random choices, for comparison
        if not r or not view or not plain:
            continue
        astc = [v for k, v in view["policies"].items() if k.startswith("astc")][0]["psnr_all"]
        big, refc = r["psnr_all_by_frames"]["big"], r["psnr_all_by_frames"]["reference"]
        need = next((n for n in r["frames"] if big[str(n)] > astc), None)
        pb = plain["psnr_all_by_frames"]["big"]
        slim.append({"material": material, "run": r["run_id"], "big": big, "trilinear": r["trilinear_psnr_all"]["big"], "astc": astc,
                     "frames_to_pass_astc": need, "random_run": plain["run_id"], "big_random": pb})
        out.append("| %s | %s (%s) | %.2f | %.2f | %s | %.2f, %.2f | %.2f, %.2f (%s) |" % (
            material, ", ".join("%.2f" % big[str(n)] for n in r["frames"]), r["run_id"], r["trilinear_psnr_all"]["big"], astc,
            need if need else "more than 32", refc["1"], refc["16"], pb["8"], pb["16"], plain["run_id"]))
    if slim:
        med = lambda v: (sorted(v)[(len(v) - 1) // 2] + sorted(v)[len(v) // 2]) / 2.0  # noqa: E731
        for n in ("1", "4", "8", "16", "32"):
            d = [x["big"][n] - x["trilinear"] for x in slim]
            a = [x["big"][n] - x["astc"] for x in slim]
            out.append("")
            out.append("N = %s: %.2f to %.2f dB against our full trilinear (median %.2f); %+.2f to %+.2f dB against ASTC with hardware trilinear (median %+.2f), above ASTC on %d of %d." % (
                n, min(d), max(d), med(d), min(a), max(a), med(a), sum(v > 0 for v in a), len(a)))
    extra = []
    for folder in ("hutong_wall_Amip2_4.57bpp", "hutong_wall_Amip2c32_d2_4.57bpp", "standin_bricks_Amip2_4.57bpp", "standin_bricks_Amip2c32_d2_4.57bpp"):
        r = last("p14_3_stochastic_seq_" + folder)
        if r and "small" in r["psnr_all_by_frames"]:
            c = r["psnr_all_by_frames"]["small"]
            extra.append("| %s, %s | %d,%d | %s (%s) | %.2f |" % (r["material"], "decay 2" if "_d2_" in folder else "decay 4", r["hidden"]["small"],
                         r["hidden"]["small"], ", ".join("%.2f" % c[str(n)] for n in r["frames"]), r["run_id"], r["trilinear_psnr_all"]["small"]))
    if extra:
        out += ["", "## The cheap decoders of the two-decoder files", "",
                "| material, file | cheap decoder | N = 1, 2, 4, 8, 16, 32 frames (run) | with full trilinear |", "|---|---|---|---|"] + extra
    open("results/figures/stochastic_table.md", "w").write("\n".join(out) + "\n")
    json.dump(slim, open("results/stochastic_report.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        for f in sys.argv[1:]:
            render(f)
