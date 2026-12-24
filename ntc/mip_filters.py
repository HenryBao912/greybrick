"""Mip filters for P43 and the scoring that the v3c script and the RTXNTC script share. No PyTorch: a pod runs this.

All levels are uint8 (m, m, 8) in the order of ntc.data.SLICES, m a power of two. Each level is made from the previous
8-bit level with a 2x2 box average. Both filters take any level as their start: stored(level1) gives the levels 1 to 1x1.

  stored  the arithmetic of ntc.mips.build_mips (copied, because that module imports PyTorch): every channel is averaged
          as the stored value, and the normal is scaled back to length 1 after the average.
  light   color goes through the sRGB transfer curve to linear light, is averaged, and goes back. Roughness and AO are
          averaged as stored. Each of the four normals is scaled to length 1, then they are averaged and scaled again.
"""
import numpy as np

from ntc import metrics
from ntc.data import SLICES, renormalize_u8

WORD_LEVELS = (1, 2, 3, 4, 5)       # the levels of the rule
MIN_MEDIAN, MIN_GAIN = 0.5, -1.0    # YES: every median above the first, no gain below the second
MATERIALS_IN_WORD = 8


# ---- the two filters ---------------------------------------------------------------------------------------------------
def _box(a):
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def _next_stored(level):
    a = metrics.to_u8(_box(level.astype(np.float64)) / 255.0)
    a[..., SLICES["normal"]] = renormalize_u8(a[..., SLICES["normal"]])
    return a


def srgb_to_linear(c):
    """The exact piecewise sRGB curve, values in 0..1."""
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0.0) ** (1 / 2.4) - 0.055)


def _unit(n):
    """Scale to length 1, with the guard of renormalize_u8 for a zero vector."""
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)


def _next_light(level):
    a = level.astype(np.float64)
    out = metrics.to_u8(_box(a) / 255.0)                            # roughness and AO stay this
    color = SLICES["color"]
    out[..., color] = metrics.to_u8(linear_to_srgb(_box(srgb_to_linear(a[..., color] / 255.0))))
    n = _unit(_box(_unit(a[..., SLICES["normal"]] / 255.0 * 2.0 - 1.0)))
    out[..., SLICES["normal"]] = np.clip(np.round((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return out


def _chain(start, step):
    size = start.shape[0]
    assert start.dtype == np.uint8 and start.ndim == 3 and start.shape == (size, size, 8), "uint8 (m, m, 8) expected"
    assert size > 0 and size & (size - 1) == 0, "a power of two expected"
    levels = [start]
    while levels[-1].shape[0] > 1:
        levels.append(step(levels[-1]))
    return levels


def stored(level_u8):
    """[level_u8 .. 1x1] with the filter of the reference chain."""
    return _chain(level_u8, _next_stored)


def light(level_u8):
    """[level_u8 .. 1x1] with the filter that averages color in linear light."""
    return _chain(level_u8, _next_light)


# ---- scoring -----------------------------------------------------------------------------------------------------------
def _psnr(m):
    """None for an exact level (MSE 0): JSON has no infinity."""
    return None if m == 0 else metrics.psnr_from_mse(m)


def diff(a, b):
    """a - b, or None if one of them is exact."""
    return None if a is None or b is None else a - b


def _maps(ref, out):
    return {k: (v if np.isfinite(v) else None) for k, v in metrics.evaluate(ref, out).items() if k != "psnr_all"}


def score(ref, light_ref, own):
    """One entry for each level k of own (the decoded chain of a file, at least levels 0 to 5).

    ref: the reference chain (stored), light_ref: light(ref[0]). From level 1 on an entry has the made level of each filter,
    made from own[0]; from level 2 on also the level made from own[1] with "stored"."""
    assert len(own) > WORD_LEVELS[-1], "the decode needs at least the levels 0 to %d, it has %d" % (WORD_LEVELS[-1], len(own))
    made, made_light, from1 = stored(own[0]), light(own[0]), stored(own[1])
    out = []
    for k, o in enumerate(own):
        assert o.shape == ref[k].shape, "level %d: %s against %s" % (k, o.shape, ref[k].shape)
        own_mse = metrics.mse(ref[k], o)
        e = {"level": k, "size": int(o.shape[0]), "own_mse": own_mse, "own_psnr": _psnr(own_mse)}
        if k >= 1:
            m = metrics.mse(ref[k], made[k])
            e.update(made_mse=m, made_psnr=_psnr(m), gain=diff(_psnr(m), e["own_psnr"]))
            ml, ol = metrics.mse(light_ref[k], made_light[k]), metrics.mse(light_ref[k], o)
            e["light"] = {"made_mse": ml, "made_psnr": _psnr(ml), "own_mse_light": ol, "own_psnr_light": _psnr(ol),
                          "gain_each": diff(_psnr(ml), e["own_psnr"]), "gain_light": diff(_psnr(ml), _psnr(ol))}
        if k >= 2:
            f = metrics.mse(ref[k], from1[k - 1])
            e["from1"] = {"mse": f, "psnr": _psnr(f), "gain": diff(_psnr(f), e["own_psnr"])}
        if k in WORD_LEVELS:
            e["maps"] = {"own": _maps(ref[k], o), "made": _maps(ref[k], made[k])}
        out.append(e)
    return out


GAIN_KEYS = {"stored": ("gain",), "gain_each": ("light", "gain_each"), "gain_light": ("light", "gain_light"),
             "from1": ("from1", "gain")}


def gain_of(entry, key):
    """The gain of one level entry, or None (an exact level, or a level that has no such number)."""
    for k in GAIN_KEYS[key]:
        entry = entry.get(k) if isinstance(entry, dict) else None
    return entry


def gains(records, key, levels=WORD_LEVELS):
    """{material: {level: gain}} from records {material: {"levels": [...]}}."""
    return {m: {k: gain_of(r["levels"][k], key) for k in levels} for m, r in records.items()}


def median(values):
    """Median of finite numbers: for 8 the mean of the 4th and the 5th value."""
    v = sorted(values)
    assert v and all(np.isfinite(x) for x in v), "a median needs finite values"
    return v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])


def level_figures(table):
    """{level: median, smallest, largest, count above 0} of {material: {level: gain}} for the levels of the rule."""
    out = {}
    for k in WORD_LEVELS:
        values = [table[m][k] for m in table]
        if any(v is None or not np.isfinite(v) for v in values):
            raise ValueError("level %d has a gain that is not finite (an exact level): no median is taken" % k)
        out[k] = {"median": median(values), "smallest": min(values), "largest": max(values), "above": sum(v > 0 for v in values),
                  "n": len(values)}
    return out


def word(table):
    """YES or NO of the rule, on unrounded numbers. table: {material: {level: gain}} with eight materials."""
    assert len(table) == MATERIALS_IN_WORD, "the rule needs %d materials, there are %d" % (MATERIALS_IN_WORD, len(table))
    figures = level_figures(table)
    ok = all(f["median"] > MIN_MEDIAN and not f["smallest"] < MIN_GAIN for f in figures.values())
    return "YES" if ok else "NO"
