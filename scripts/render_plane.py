"""A worked example for the two-decoder file (P11.8): a ground plane seen in perspective.

Usage: scripts/render_plane.py FOLDER [ASTC_RUN_ID]     FOLDER written by compress.py --mips --two-decoders
ASTC_RUN_ID: an ASTC chain run in results/runs.jsonl; the same view is then also rendered through that ASTC chain.
For every screen pixel: where the view ray hits the plane, which mip level a GPU would pick there
(from how many texels the pixel covers), and ONE texel read at that level (point sampling, no filter).
The same lookup is done in the reference mips and in the decoded mips, for three policies:
  big    the 64,64 decoder for every pixel
  small  the 16,16 decoder for every pixel
  mixed  the 64,64 decoder on mip level 0 (near), the 16,16 decoder on every other level (far)
This is one camera and one material, a worked example and not a benchmark. No shader runs here:
the cost is multiply-adds per pixel, counted, not timed.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import mip_container  # noqa: E402
from ntc.astc import astc_material  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import log_run  # noqa: E402

W, H, FOV_DEG, CAM_HEIGHT, PITCH_DEG = 1280, 720, 60.0, 1.0, 25.0


def plane_lookup(size, tile):
    """Per screen pixel: texel coordinates in level 0 (float), mip level, and a mask of pixels that see the plane."""
    half = np.tan(np.radians(FOV_DEG) / 2)
    px = (np.arange(W) + 0.5) / W * 2 - 1
    py = 1 - (np.arange(H) + 0.5) / H * 2
    sx, sy = np.meshgrid(px * half * W / H, py * half)
    p = np.radians(PITCH_DEG)
    # Camera looks along +y, tilted down by the pitch. World z is up, the plane is z = 0.
    # forward = (0, cos p, -sin p), up = (0, sin p, cos p), right = (1, 0, 0); ray = forward + sx * right + sy * up.
    dy = np.cos(p) + sy * np.sin(p)
    dz = -np.sin(p) + sy * np.cos(p)
    hit = dz < -1e-6
    t = np.where(hit, -CAM_HEIGHT / np.where(hit, dz, -1.0), 0.0)
    u, v = sx * t / tile * size, dy * t / tile * size          # texel coordinates in level 0; the texture repeats
    # Texels covered by one pixel step: the larger of the two screen directions, as a GPU does.
    du = np.hypot(np.gradient(u, axis=1), np.gradient(v, axis=1))
    dv = np.hypot(np.gradient(u, axis=0), np.gradient(v, axis=0))
    lod = np.log2(np.maximum(np.maximum(du, dv), 1e-9))
    return u, v, lod, hit


def sample(mips, u, v, level):
    """One texel per pixel from the level chosen for that pixel. Returns (H, W, 8) uint8."""
    out = np.zeros(u.shape + (8,), np.uint8)
    for k in np.unique(level):
        m = level == k
        s = mips[k].shape[0]
        x = np.floor(u[m] / 2 ** k).astype(np.int64) % s
        y = np.floor(v[m] / 2 ** k).astype(np.int64) % s
        out[m] = mips[k][y, x]
    return out


def psnr(a, b, mask):
    err = (a[mask].astype(np.float64) - b[mask].astype(np.float64)) ** 2
    return float(10 * np.log10(255.0 ** 2 / err.mean()))


def main():
    folder = sys.argv[1]
    tile = 4.0                                                  # world units covered by one copy of the texture
    header = json.load(open(os.path.join(folder, "header.json")))
    cfg = header["cfg"]
    ref = build_mips(load_material(cfg["material"], cfg.get("size"))[0])
    model = mip_container.load(folder)
    big = [model.decode_level(k) for k in range(len(ref))]
    model.use_aux = True
    small = [model.decode_level(k) for k in range(len(ref))]
    cost_big, cost_small = model.mlp_madds(), model.mlp_madds(model.aux)
    u, v, lod, hit = plane_lookup(ref[0].shape[0], tile)
    level = np.clip(np.round(lod), 0, len(ref) - 1).astype(np.int64)
    img_ref, img_big, img_small = sample(ref, u, v, level), sample(big, u, v, level), sample(small, u, v, level)
    near = (level == 0)[..., None]
    img_mixed = np.where(near, img_big, img_small)
    share = [float(((level == k) & hit).sum() / hit.sum()) for k in range(len(ref))]
    rows = {"big": (img_big, cost_big), "small": (img_small, cost_small),
            "mixed": (img_mixed, share[0] * cost_big + (1 - share[0]) * cost_small)}
    tag = os.path.basename(os.path.normpath(folder))
    if len(sys.argv) > 2:  # the same view through an ASTC chain (decoded by astcenc, as in ntc/mip_run.py)
        astc_run = [r for r in map(json.loads, open("results/runs.jsonl")) if r["run_id"] == sys.argv[2]][0]
        work = "runs_cache/plane_astc_%s/level%%d" % material_tag(cfg["material"])
        astc = [astc_material(m, astc_run["config"]["blocks"], work % k)[0] for k, m in enumerate(ref)]
        rows["astc " + sys.argv[2]] = (sample(astc, u, v, level), 0.0)
    rec = {"method": "ours", "codec": "A-mip", "name": "p11_8_plane_" + tag, "material": material_tag(cfg["material"]),
           "resolution": ref[0].shape[0], "mip": "rendered plane, point sampling, one decode per pixel",
           "camera": {"screen": [W, H], "fov_deg": FOV_DEG, "height": CAM_HEIGHT, "pitch_deg": PITCH_DEG, "tile": tile},
           "magnified_share": float(((lod < -0.5) & hit).sum() / hit.sum()),
           "level_share": share, "folder": folder, "policies": {
               name: {"psnr_all": psnr(img_ref, img, hit), "psnr_color": psnr(img_ref[..., :3], img[..., :3], hit),
                      "madds_per_pixel": cost} for name, (img, cost) in rows.items()}}
    rec["run_id"] = log_run(rec)
    print(rec["run_id"], tag, "pixels by mip level:", " ".join("%.1f%%" % (100 * s) for s in share[:8]))
    for name, pol in rec["policies"].items():
        print("  %-11s all-channel PSNR %.2f dB  color %.2f dB  %6.0f multiply-adds per pixel" % (
            name, pol["psnr_all"], pol["psnr_color"], pol["madds_per_pixel"]))
    os.makedirs("results/figures", exist_ok=True)
    shown = [img_ref, img_big, img_mixed, img_small] + [img for name, (img, _) in rows.items() if name.startswith("astc")]
    strip = np.concatenate([img[..., :3] * hit[..., None] for img in shown], axis=0)
    Image.fromarray(strip).save("results/figures/plane_%s.png" % tag)
    print("  wrote results/figures/plane_%s.png (top to bottom: reference, big, mixed, small, then ASTC if given; color only)" % tag)


if __name__ == "__main__":
    main()
