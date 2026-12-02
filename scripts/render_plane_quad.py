"""P15.2: quad-shared filtering (四像素共享过滤) in the plane view: ONE decode per pixel, no frames averaged, no noise.

Usage: scripts/render_plane_quad.py FOLDER [FOLDER ...]      chain folders (one or two decoders)
Env:   CAMERAS = comma list of default, steep, grazing, close (default: all four)     RULES = comma list (default: all)
ASTC (the -thorough chain of equal memory, as scripts/render_plane_trilinear.py) is rendered with trilinear filtering,
which its hardware does for free, and scored against the same two targets.
A GPU shades pixels in 2x2 quads, and a fragment shader can read its quad neighbours' values through dfdx and dfdy.
So: each of the four pixels decodes ONE texel, the quad then holds four decoded texels, and every pixel filters with
those of the four that belong to its own trilinear footprint (8 texels: 4 on each of the two nearest levels).
Nothing is random and nothing is averaged over time. The rules differ in WHICH texel each pixel decodes:
  point     its own heaviest texel, nothing shared (plain point sampling from the 8; the baseline for "one decode")
  own       its own heaviest texel, shared
  greedy    in pixel order, the texel of its own footprint with the largest weight summed over the whole quad that
            no earlier pixel took; all levels filtered together
  greedy_l  the same choice; each level is filtered on its own and the two levels are blended by the level fraction
  dither    two pixels of the quad choose on the finer level and two on the coarser one (greedy inside the level);
            levels blended by the level fraction
  coarse    the 2x2 texels around the quad centre on the coarser level, shared; every pixel does a bilinear blend of
            them (bilinear on one level, slightly blurred)
  near      the same on the nearest level (round the level in place of rounding up)
  two       TWO decodes per pixel: the 2x2 block around the quad centre on the finer level and the 2x2 block on the
            coarser level, both shared, blended by each pixel's level fraction (a trilinear lookup from shared blocks)
Two targets, both from the uncompressed reference:
  trilinear   the trilinear view, as scripts/render_plane_trilinear.py. It favours any method that does trilinear.
  ideal       a supersampled view: 4x4 trilinear samples per pixel, averaged (close to the true average of the
              texture under each pixel). It favours no filter, so it can judge a mode that changes the filter.
"reference" rows put the uncompressed texture through the same rule: the error of the filter approximation alone.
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
from render_plane_trilinear import trilinear  # noqa: E402

CAMERAS = {"default": (25.0, 4.0), "steep": (60.0, 4.0), "grazing": (10.0, 2.0), "close": (25.0, 40.0)}   # pitch, world size of one texture copy
RULES = ("point", "own", "greedy", "greedy_l", "dither", "coarse", "near", "two")
SS = 4                                                                              # supersampling per axis for the ideal target
CORNERS = ((0, 0), (1, 0), (0, 1), (1, 1))


def quads(a):
    """(H, W, ...) -> (H/2, W/2, 4, ...): the four pixels of every 2x2 quad, in the order of CORNERS (x, y)."""
    return np.stack([a[dy::2, dx::2] for dx, dy in CORNERS], axis=2)


def unquads(q):
    out = np.zeros((q.shape[0] * 2, q.shape[1] * 2) + q.shape[3:], q.dtype)
    for i, (dx, dy) in enumerate(CORNERS):
        out[dy::2, dx::2] = q[:, :, i]
    return out


def footprint(u, v, lod, n_levels, size):
    """The 8 texels of a trilinear lookup. Returns level, x, y, trilinear weight, bilinear weight, each (..., 8);
    entries 0 to 3 are the finer level, 4 to 7 the coarser one."""
    lod = np.clip(lod, 0, n_levels - 1)
    lo = np.floor(lod).astype(np.int64)
    frac = lod - lo
    level, xs, ys, w, bw = [], [], [], [], []
    for k, share in ((lo, 1 - frac), (np.minimum(lo + 1, n_levels - 1), frac)):
        s = size >> k
        fx, fy = u / 2.0 ** k - 0.5, v / 2.0 ** k - 0.5
        x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        ax, ay = fx - x0, fy - y0
        for dx, dy in CORNERS:
            b = (ax if dx else 1 - ax) * (ay if dy else 1 - ay)
            level.append(k), xs.append((x0 + dx) % s), ys.append((y0 + dy) % s), w.append(b * share), bw.append(b)
    return [np.stack(a, axis=-1) for a in (level, xs, ys, w, bw)]


def fetch(mips, level, x, y):
    out = np.zeros(level.shape + (8,), np.float64)
    for k in np.unique(level):
        m = level == k
        out[m] = mips[k][y[m], x[m]]
    return out


def choose(rule, key, w, hi):
    """Which texel each pixel of a quad decodes. key, w: (R, Q, 4, 8); hi: True for coarser-level entries.
    Returns the chosen texel key per pixel (R, Q, 4)."""
    same = key[:, :, :, :, None, None] == key[:, :, None, None, :, :]             # (R, Q, pixel, tap, pixel, tap)
    total = (same * w[:, :, None, None, :, :].astype(np.float32)).sum(axis=(4, 5))  # weight of this texel over the whole quad
    chosen = np.zeros(key.shape[:3], np.int64)
    for i in range(4):
        score = (w if rule in ("point", "own") else total)[:, :, i, :].astype(np.float64)
        if rule == "dither":                                                        # pixels 0 and 3 prefer the finer level, 1 and 2 the coarser
            wanted = hi[None, None, :] if i in (1, 2) else ~hi[None, None, :]
            score = np.where(wanted, score, score * 1e-3)
        if rule != "point" and rule != "own":
            taken = (key[:, :, i, :, None] == chosen[:, :, None, :i]).any(axis=-1)
            score = np.where(taken, -1.0, score)                                   # a texel is decoded once per quad
        pick = score.argmax(axis=-1)
        chosen[:, :, i] = np.take_along_axis(key[:, :, i, :], pick[..., None], axis=-1)[..., 0]
    return chosen


def filter_quad(rule, chosen, key, w, bw, frac, texels, hi):
    """Every pixel filters with the quad's four decoded texels that are in its own footprint. texels: (R, Q, 4, 8, 8)."""
    if rule == "point":
        have = key == chosen[:, :, :, None]                                        # only its own decode
    else:
        have = (key[..., None] == chosen[:, :, None, None, :]).any(axis=-1)       # anything the quad decoded
    if rule in ("point", "own", "greedy"):
        ww = w * have
        return (ww[..., None] * texels).sum(axis=3) / ww.sum(axis=3)[..., None]
    parts, got = [], []
    for sel in (~hi, hi):                                                          # each level on its own, then blend by the fraction
        ww = bw[..., sel] * have[..., sel]
        den = ww.sum(axis=3)
        parts.append((ww[..., None] * texels[:, :, :, sel]).sum(axis=3) / np.maximum(den, 1e-12)[..., None])
        got.append(den > 0)
    f = np.where(got[0] & got[1], frac, np.where(got[1], 1.0, 0.0))[..., None]   # one level missing: use the other alone
    return parts[0] * (1 - f) + parts[1] * f


def block(chain, u, v, k, size):
    """The 2x2 texels around the quad centre on level k (one level per quad), shared by the quad; each pixel blends
    them with its own bilinear weights, clamped when the pixel lies outside the block. Returns (H/2, W/2, 4, 8)."""
    uq, vq = quads(u), quads(v)
    s = size >> k
    cx, cy = uq.mean(axis=2) / 2.0 ** k - 0.5, vq.mean(axis=2) / 2.0 ** k - 0.5
    x0, y0 = np.floor(cx).astype(np.int64), np.floor(cy).astype(np.int64)
    out = np.zeros(uq.shape + (8,))
    ax = np.clip(uq / 2.0 ** k[..., None] - 0.5 - x0[..., None], 0, 1)[..., None]
    ay = np.clip(vq / 2.0 ** k[..., None] - 0.5 - y0[..., None], 0, 1)[..., None]
    for dx, dy in CORNERS:
        t = fetch(chain, k, (x0 + dx) % s, (y0 + dy) % s)[:, :, None, :]
        out += t * (ax if dx else 1 - ax) * (ay if dy else 1 - ay)
    return out


def blocks(rule, chain, u, v, lod, n_levels, size):
    lq = quads(np.clip(lod, 0, n_levels - 1))
    mean = lq.mean(axis=2)
    top = n_levels - 1
    if rule == "coarse":
        return unquads(block(chain, u, v, np.minimum(np.ceil(mean).astype(np.int64), top), size))
    if rule == "near":
        return unquads(block(chain, u, v, np.minimum(np.floor(mean + 0.5).astype(np.int64), top), size))
    lo = np.floor(mean).astype(np.int64)                                            # "two": both levels, 8 decodes per quad
    f = np.clip(lq - lo[..., None], 0, 1)[..., None]
    return unquads(block(chain, u, v, lo, size) * (1 - f) + block(chain, u, v, np.minimum(lo + 1, top), size) * f)


def render_rule(rule, chains, u, v, lod, n_levels, size, rows=24):
    """The view of every chain under one rule. Returns {chain name: image}, and the share of decodes that were used."""
    if rule in ("coarse", "near", "two"):
        return {name: blocks(rule, chain, u, v, lod, n_levels, size) for name, chain in chains.items()}
    level, x, y, w, bw = (quads(a) for a in footprint(u, v, lod, n_levels, size))
    frac = quads(np.clip(lod, 0, n_levels - 1) % 1.0)
    key = level * (1 << 44) + y * (1 << 22) + x
    hi = np.arange(8) >= 4
    images = {name: np.zeros(key.shape[:3] + (8,)) for name in chains}
    for r in range(0, key.shape[0], rows):                                          # in strips, to bound memory
        sl = slice(r, r + rows)
        chosen = choose(rule, key[sl], w[sl], hi)
        for name, chain in chains.items():
            texels = fetch(chain, level[sl], x[sl], y[sl])
            images[name][sl] = filter_quad(rule, chosen, key[sl], w[sl], bw[sl], frac[sl], texels, hi)
    return {name: unquads(img) for name, img in images.items()}


def ideal_view(ref, size, tile):
    """The supersampled target: SS x SS trilinear samples per pixel (each at its own, finer level), averaged."""
    w, h = rp.W, rp.H
    rp.W, rp.H = w * SS, h * SS
    u, v, lod, _ = plane_lookup(size, tile)
    rp.W, rp.H = w, h
    out = np.zeros((h, w, 8))
    for r in range(0, h, 40):                                                       # in strips, to bound memory
        sl = slice(r * SS, (r + 40) * SS)
        fine = trilinear(ref, u[sl], v[sl], lod[sl])[0]
        out[r:r + 40] = fine.reshape(-1, SS, w, SS, 8).mean(axis=(1, 3))
    return out


def render(folder):
    cameras = [c for c in os.environ.get("CAMERAS", ",".join(CAMERAS)).split(",") if c]
    rules = [r for r in os.environ.get("RULES", ",".join(RULES)).split(",") if r]
    cfg = json.load(open(os.path.join(folder, "header.json")))["cfg"]
    material = material_tag(cfg["material"])
    ref = build_mips(load_material(cfg["material"], cfg.get("size"))[0])
    model = mip_container.load(folder)
    chains = {"reference": ref, "big": [model.decode_level(k) for k in range(len(ref))]}
    if model.aux is not None:
        model.use_aux = True
        chains["small"] = [model.decode_level(k) for k in range(len(ref))]
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    astc_id = {row["material"]: row["astc_same_bits"] for row in json.load(open("results/mip_report.json"))}[material]
    blocks_of = [r for r in runs if r["run_id"] == astc_id][0]["config"]["blocks"]
    astc = [astc_material(m, blocks_of, "runs_cache/quad_astc_%s/level%d" % (material, k))[0] for k, m in enumerate(ref)]
    size = ref[0].shape[0]
    tag = os.path.basename(os.path.normpath(folder))
    for camera in cameras:
        rp.PITCH_DEG, tile = CAMERAS[camera]
        u, v, lod, hit = plane_lookup(size, tile)
        targets = {"trilinear": trilinear(ref, u, v, lod)[0], "ideal": ideal_view(ref, size, tile)}
        score = lambda img: {t: psnr(g, img, hit) if (g != img)[hit].any() else None for t, g in targets.items()}  # noqa: E731
        rec = {"method": "ours", "codec": "A-mip", "name": "p15_2_quad_%s_%s" % (tag, camera), "camera": camera, "material": material,
               "resolution": size, "mip": "rendered plane, quad-shared filtering, one or two lookups per pixel, single frame",
               "folder": folder, "magnified_share": float(((lod < 0) & hit).sum() / hit.sum()),
               "decodes_per_pixel": {r: 2 if r == "two" else 1 for r in rules},
               "full_trilinear": {name: score(trilinear(chain, u, v, lod)[0]) for name, chain in chains.items()},
               "astc_hardware_trilinear": score(trilinear(astc, u, v, lod)[0]), "astc_run": astc_id,
               "hidden": {"big": cfg["hidden"][0], "small": (cfg.get("aux_hidden") or [None])[0]}, "rules": {}}
        for rule in rules:
            images = render_rule(rule, chains, u, v, lod, len(ref), size)
            rec["rules"][rule] = {name: score(img) for name, img in images.items()}
        rec["run_id"] = log_run(rec)
        show = lambda sc: "%s / %.2f" % ("exact" if sc["trilinear"] is None else "%.2f" % sc["trilinear"], sc["ideal"])  # noqa: E731
        print(rec["run_id"], tag, camera, "magnified pixels: %.0f%%" % (100 * rec["magnified_share"]), "   (against trilinear / against ideal)")
        print("  %-11s %s" % ("ASTC hw", show(rec["astc_hardware_trilinear"])))
        for rule, scores in [("trilinear 8", rec["full_trilinear"])] + list(rec["rules"].items()):
            print("  %-11s %s" % (rule, "  ".join("%s %s" % (n, show(sc)) for n, sc in scores.items())), flush=True)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        render(f)
