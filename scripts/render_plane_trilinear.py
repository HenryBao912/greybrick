"""P12.3: the plane example of scripts/render_plane.py with real trilinear filtering (三线性过滤).

Usage: scripts/render_plane_trilinear.py FOLDER ASTC_RUN_ID
Per pixel: a bilinear sample (4 texels) on each of the two nearest mip levels, blended by the fractional
level, as a GPU sampler does. For our codec that is 8 decodes per pixel. The same lookup is done in the
reference mips, in our decoded mips (big, small, mixed = big on level 0 and small on the other levels)
and in the decoded ASTC mips. Values stay floating point; nothing is re-rounded to 8 bits.
Same camera as render_plane.py. One view, a worked example. The cost is counted, not timed.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ntc import mip_container  # noqa: E402
from ntc.astc import astc_material  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import log_run  # noqa: E402
import render_plane as rp  # noqa: E402
from render_plane import plane_lookup, psnr  # noqa: E402


def bilinear(mip, u, v, k):
    """Bilinear sample of level k at level-0 texel coordinates u, v (texture repeats). Returns float (N, 8)."""
    s = mip.shape[0]
    fx, fy = u / 2 ** k - 0.5, v / 2 ** k - 0.5          # texel centres sit at integer + 0.5
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    ax, ay = (fx - x0)[:, None], (fy - y0)[:, None]
    x0, y0, x1, y1 = x0 % s, y0 % s, (x0 + 1) % s, (y0 + 1) % s
    m = mip.astype(np.float64)
    return (m[y0, x0] * (1 - ax) + m[y0, x1] * ax) * (1 - ay) + (m[y1, x0] * (1 - ax) + m[y1, x1] * ax) * ay


def trilinear(mips, u, v, lod):
    lod = np.clip(lod, 0, len(mips) - 1)
    lo = np.floor(lod).astype(np.int64)
    frac = (lod - lo)[..., None]
    out = np.zeros(u.shape + (8,))
    for k in np.unique(lo):
        m = lo == k
        hi = min(k + 1, len(mips) - 1)
        out[m] = bilinear(mips[k], u[m], v[m], k) * (1 - frac[m]) + bilinear(mips[hi], u[m], v[m], hi) * frac[m]
    return out, lo, frac[..., 0]


def main():
    folder, astc_id = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(folder, "header.json")))["cfg"]
    ref = build_mips(load_material(cfg["material"], cfg.get("size"))[0])
    model = mip_container.load(folder)
    big = [model.decode_level(k) for k in range(len(ref))]
    two = model.aux is not None                           # a one-decoder folder gives the "big" row only
    model.use_aux = two
    small = [model.decode_level(k) for k in range(len(ref))] if two else big
    c_big, c_small = model.mlp_madds(), model.mlp_madds(model.aux) if two else model.mlp_madds()
    astc_run = [r for r in map(json.loads, open("results/runs.jsonl")) if r["run_id"] == astc_id][0]
    work = "runs_cache/plane_astc_%s/level%%d" % material_tag(cfg["material"])
    astc = [astc_material(m, astc_run["config"]["blocks"], work % k)[0] for k, m in enumerate(ref)]
    # CAMERA (P13.6): "steep" looks 60 degrees down; "grazing" looks 10 degrees down with a denser texture. Default: 25 degrees.
    camera = os.environ.get("CAMERA", "")
    rp.PITCH_DEG, tile = {"": (25.0, 4.0), "steep": (60.0, 4.0), "grazing": (10.0, 2.0)}[camera]
    u, v, lod, hit = plane_lookup(ref[0].shape[0], tile)
    img_ref, lo, frac = trilinear(ref, u, v, lod)
    # Decodes per pixel: 4 on the lower level, 4 more on the next one when the blend needs it.
    second = (frac > 0)[hit]
    near = (lo == 0)[hit]
    cost = {"big": 4 * c_big * (1 + second).mean(), "small": 4 * c_small * (1 + second).mean(),
            "mixed": (4 * np.where(near, c_big, c_small) + 4 * c_small * second).mean(), "astc " + astc_id: 0.0}
    chains = {"big": big, "small": small, "mixed": [big[0]] + small[1:], "astc " + astc_id: astc}
    if not two:
        chains = {"big": big, "astc " + astc_id: astc}
    tag = os.path.basename(os.path.normpath(folder))
    rec = {"method": "ours", "codec": "A-mip", "name": "p12_3_plane_trilinear_" + tag + ("_" + camera if camera else ""),
           "camera": camera or "default", "level_share": [float(((lo == k) & hit).sum() / hit.sum()) for k in range(8)], "material": material_tag(cfg["material"]),
           "resolution": ref[0].shape[0], "mip": "rendered plane, trilinear filtering, up to 8 lookups per pixel",
           "folder": folder, "policies": {}}
    for name, chain in chains.items():
        img = trilinear(chain, u, v, lod)[0]
        rec["policies"][name] = {"psnr_all": psnr(img_ref, img, hit), "psnr_color": psnr(img_ref[..., :3], img[..., :3], hit),
                                 "madds_per_pixel": float(cost[name])}
    rec["run_id"] = log_run(rec)
    print(rec["run_id"], tag, "trilinear")
    for name, pol in rec["policies"].items():
        print("  %-11s all-channel PSNR %.2f dB  color %.2f dB  %6.0f multiply-adds per pixel" % (
            name, pol["psnr_all"], pol["psnr_color"], pol["madds_per_pixel"]))


if __name__ == "__main__":
    main()
