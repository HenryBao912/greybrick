"""P43: the mip filters, the word of the rule, the whole path of experiments/p43_mips.py on a tiny random file, and
scripts/rtxntc_mips.py on a fake folder of decoded images. Synthetic data only. Run: python tests/test_p43_mips.py"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("", "experiments", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, p))

import p43_mips                                                       # noqa: E402
import rtxntc_mips                                                    # noqa: E402
from ntc import mip_filters as mf                                     # noqa: E402

rng = np.random.default_rng(43)


def noise(size):
    return rng.integers(0, 256, (size, size, 8), dtype=np.uint8)


def stored_is_build_mips():
    from ntc.mips import build_mips
    n = 0
    for size in (2, 4, 8, 16, 32, 64):
        for _ in range(3):
            a = noise(size)
            x, y = mf.stored(a), build_mips(a)
            assert len(x) == len(y) == int(math.log2(size)) + 1
            assert all(p.shape == q.shape and p.dtype == q.dtype and p.tobytes() == q.tobytes() for p, q in zip(x, y))
            n += 1
    from_1 = mf.stored(mf.stored(a)[1])
    assert all(np.array_equal(p, q) for p, q in zip(from_1, mf.stored(a)[1:]))   # a chain from level 1 is its tail
    print("ok   stored equals build_mips, byte for byte, on %d random arrays of size 2 to 64; a start at level 1 is the tail" % n)


def light_slow(level):
    """One level of the light filter, one texel at a time, in plain Python."""
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    def srgb(x):
        return x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055

    def u8(x):
        return max(0, min(255, round(x * 255.0)))                     # round() is half to even, as np.round

    def unit(v):
        length = max(math.sqrt(sum(c * c for c in v)), 1e-8)
        return [c / length for c in v]
    m = level.shape[0] // 2
    out = np.zeros((m, m, 8), np.uint8)
    for y in range(m):
        for x in range(m):
            four = [[int(v) for v in level[2 * y + j, 2 * x + i]] for j in (0, 1) for i in (0, 1)]
            for c in range(3):
                out[y, x, c] = u8(srgb(sum(lin(t[c] / 255.0) for t in four) / 4.0))
            normals = [unit([t[c] / 255.0 * 2.0 - 1.0 for c in (3, 4, 5)]) for t in four]
            n = unit([sum(v[i] for v in normals) / 4.0 for i in range(3)])
            for i in range(3):
                out[y, x, 3 + i] = u8(n[i] * 0.5 + 0.5)
            for c in (6, 7):
                out[y, x, c] = u8(sum(t[c] for t in four) / 4.0 / 255.0)
    return out


def light_filter():
    a = noise(16)
    a[0:2, 0:2, 0:3] = [[[0, 5, 10], [11, 0, 255]], [[10, 11, 0], [1, 255, 3]]]   # around the toe of the sRGB curve
    got, level = mf.light(a), a
    assert len(got) == 5
    for k in range(1, 5):
        level = light_slow(level)
        assert np.array_equal(got[k], level), "level %d differs from the per-texel reference" % k
    assert not np.array_equal(got[1], mf.stored(a)[1])
    print("ok   light equals a per-texel reference on a random 16x16 array, all levels")
    pixels = rng.integers(0, 256, (200, 8), dtype=np.uint8)
    pixels = np.concatenate([pixels, [[0] * 8, [255] * 8, [128, 127, 10, 128, 128, 255, 11, 1]]]).astype(np.uint8)
    for pixel in pixels:
        flat = np.tile(pixel, (4, 4, 1))
        assert all(np.array_equal(p, q) for p, q in zip(mf.light(flat), mf.stored(flat)))
    print("ok   light equals stored on %d constant images" % len(pixels))


def word():
    def table(value=0.51):
        return {"m%d" % i: {k: value for k in mf.WORD_LEVELS} for i in range(8)}
    assert mf.word(table()) == "YES"
    assert mf.word(table(0.5)) == "NO"                                # exactly 0.5 is not above
    t = table(1.0)
    t["m3"][4] = -1.0
    assert mf.word(t) == "YES"                                        # exactly -1.0 is allowed
    t["m3"][4] = -1.0001
    assert mf.word(t) == "NO"
    t = table(0.0)
    for i, v in enumerate((-0.9, 0.0, 0.1, 0.4, 0.62, 0.7, 3.0, 9.0)):
        t["m%d" % i] = {k: v for k in mf.WORD_LEVELS}
    assert mf.level_figures(t)[1]["median"] == 0.5 * (0.4 + 0.62) and mf.word(t) == "YES"
    for bad in (None, float("inf"), float("nan")):
        t = table()
        t["m0"][2] = bad
        try:
            mf.word(t)
        except ValueError:
            continue
        raise AssertionError("a gain of %r went into a median" % bad)
    try:
        mf.word({k: v for k, v in list(table().items())[:7]})
    except AssertionError:
        print("ok   the word: 0.5 is NO, -1.0 is allowed, -1.0001 is NO, median of 8, no inf or nan, eight materials")
        return
    raise AssertionError("seven materials gave a word")


def tiny_file(folder):
    """A random LayeredMipCodec of size 64 with the layers of v3c, as real files."""
    import torch
    from ntc import mip_layers_container
    from ntc.mip_layers import LayeredMipCodec
    with open(os.path.join(ROOT, "out", "p36c_tiles101_v3c", "header.json")) as f:
        cfg = json.load(f)["cfg"]
    torch.manual_seed(1)
    model = LayeredMipCodec(cfg, 64)
    with torch.no_grad():
        for i, table in enumerate(model.tables):
            steps = getattr(model, "steps%d" % i)
            table.copy_(torch.floor(torch.rand_like(table) * (steps + 1)).clamp(max=steps) / steps)   # valid codes
        for mlp in (model.mlp, model.mlp_far):
            for m in mlp:
                if hasattr(m, "weight"):
                    m.weight.copy_(torch.randn_like(m.weight) * (2.0 / m.in_features) ** 0.5)
                    m.bias.copy_(torch.randn_like(m.bias) * 0.3)
    mip_layers_container.save(model, folder)


def whole_path(tmp):
    import torch
    folder = os.path.join(tmp, "tiny")
    tiny_file(folder)
    model = p43_mips.load_file(folder)
    level0 = model.decode_level(0)
    own = [model.decode_level(k) for k in range(7)]
    # The reference: near the decode, so that the numbers are not all noise.
    ref0 = np.clip(level0.astype(int) + rng.integers(-6, 7, level0.shape), 0, 255).astype(np.uint8)
    noisy = p43_mips.noise_check(folder, own[:3])
    assert noisy == {"level0_unchanged": True, "level1_unchanged": True, "level2_changed": True, "passed": True}
    wrong = [own[0], 255 - own[1], own[2]]
    assert not p43_mips.noise_check(folder, wrong)["passed"]          # a changed level 1 is seen
    print("ok   check 5: levels 0 and 1 stay, level 2 changes, with all later grids and the far decoder as noise")
    from ntc import metrics
    from ntc.mips import build_mips
    ref = build_mips(ref0)
    record = {"run_id": "t0001", "mips": [{"psnr_all": metrics.psnr(ref[k], own[k])} for k in range(6)]}
    jobs = [{"material": "m%d" % i, "name": "Material %d" % i, "folder": folder, "level0": ref0,
             "record": record} for i in range(8)]
    p43_mips.CHECKS, p43_mips.OUT, p43_mips.TABLE = (os.path.join(tmp, n) for n in ("checks.json", "made.json", "table.md"))
    torch.set_num_threads(2)
    quiet = sys.stdout
    with open(os.path.join(tmp, "stdout.txt"), "w") as sys.stdout:
        try:
            all_passed = p43_mips.check(jobs, workers=1)
            try:
                p43_mips.run(jobs, workers=1)
                stopped = False
            except SystemExit:
                stopped = True
        finally:
            sys.stdout = quiet
    done = json.load(open(p43_mips.CHECKS))
    assert not all_passed and done["checks"] == {"1": True, "2": False, "3": True, "4": True, "5": True}, done["checks"]
    assert stopped and not os.path.exists(p43_mips.OUT)
    assert set(done["note"]) == {"medians", "counts", "fault"} and "gain" not in json.dumps(done)
    print("ok   check: 1, 3, 4, 5 pass and 2 fails on a random file, no single gain is kept, and run stops")
    wrong_record = dict(record, mips=[{"psnr_all": m["psnr_all"] + 0.02} for m in record["mips"]])
    with open(os.path.join(tmp, "stdout.txt"), "w") as sys.stdout:
        try:
            p43_mips.check([dict(j, record=wrong_record) for j in jobs], workers=1)
        finally:
            sys.stdout = quiet
    assert json.load(open(p43_mips.CHECKS))["checks"]["1"] is False
    done["passed"] = True                                             # as if check 2 matched, to run the rest
    json.dump(done, open(p43_mips.CHECKS, "w"))
    with open(os.path.join(tmp, "stdout.txt"), "w") as sys.stdout:
        try:
            p43_mips.run(jobs, workers=2)                             # with the process pool
        finally:
            sys.stdout = quiet
    data = json.load(open(p43_mips.OUT))
    levels = data["materials"]["m0"]["levels"]
    assert len(levels) == 7 and data["words"] == p43_mips.words_of(data["materials"])
    made = mf.stored(own[0])
    assert abs(levels[3]["gain"] - (metrics.psnr(ref[3], made[3]) - metrics.psnr(ref[3], own[3]))) < 1e-12
    from1 = mf.stored(own[1])
    assert abs(levels[3]["from1"]["gain"] - (metrics.psnr(ref[3], from1[2]) - metrics.psnr(ref[3], own[3]))) < 1e-12
    lit, lit_ref = mf.light(own[0]), mf.light(ref0)
    assert abs(levels[2]["light"]["gain_each"] - (metrics.psnr(lit_ref[2], lit[2]) - metrics.psnr(ref[2], own[2]))) < 1e-12
    assert abs(levels[2]["light"]["gain_light"] - (metrics.psnr(lit_ref[2], lit[2]) - metrics.psnr(lit_ref[2], own[2]))) < 1e-12
    text = open(p43_mips.TABLE).read()
    assert text.splitlines()[0].startswith(("THE WORD", "THE TWO WORDS")) and "What this test does not say" in text
    with open(os.path.join(tmp, "stdout.txt"), "w") as sys.stdout:
        try:
            p43_mips.report()
            try:
                p43_mips.run(jobs, workers=1)
                again = True
            except SystemExit:
                again = False
        finally:
            sys.stdout = quiet
    assert open(p43_mips.TABLE).read() == text and not again
    # The table with cells that the random file may not have: a loss below the limit, two words, an exact small level.
    m0 = data["materials"]["m0"]["levels"]
    for r in data["materials"].values():
        for k in mf.WORD_LEVELS:
            r["levels"][k]["gain"], r["levels"][k]["light"]["gain_each"] = 1.0, 1.0
    m0[4]["gain"], m0[6]["gain"], m0[6]["made_psnr"] = -1.0001, None, None
    data["words"] = p43_mips.words_of(data["materials"])
    assert data["words"] == {"stored": "NO", "light_gain_each": "YES"}
    changed = p43_mips.table_text(data)
    assert changed.startswith("THE TWO WORDS ARE DIFFERENT") and "-1.00*" in changed and "exact" in changed
    assert "Material 0 level 4 (-1.0001 dB)" in changed
    print("ok   run, report and the second-run stop on 8 copies of the tiny file (%d levels); the numbers recompute" % len(levels))
    return folder, ref


def save_like_ntc(folder, levels):
    """Decoded images as the Vulkan path of ntc-cli saves them: one-channel maps as palette PNG with (value, 0, 0)."""
    from PIL import Image
    os.makedirs(os.path.join(folder, "mips"), exist_ok=True)
    for k, level in enumerate(levels):
        for name, sl in (("color", slice(0, 3)), ("normal", slice(3, 6)), ("roughness", 6), ("ao", 7)):
            path = os.path.join(folder, name + ".png") if k == 0 else os.path.join(folder, "mips", "%s.%02d.png" % (name, k))
            a = np.ascontiguousarray(level[..., sl])
            if a.ndim == 3:
                Image.fromarray(a).save(path)
            else:
                image = Image.frombytes("P", (a.shape[1], a.shape[0]), a.tobytes())
                image.putpalette([c for v in range(256) for c in (v, 0, 0)])
                image.save(path)


def rtxntc(tmp):
    ref = mf.stored(noise(64))
    decoded = [np.clip(a.astype(int) + rng.integers(-3, 4, a.shape), 0, 255).astype(np.uint8) for a in ref]
    folder = os.path.join(tmp, "rtxntc_m0_b3.75_seed1_vk")
    save_like_ntc(folder, decoded)
    from PIL import Image
    assert Image.open(os.path.join(folder, "roughness.png")).mode == "P"
    back = rtxntc_mips.rc.load_decoded(folder, len(ref))
    assert len(back) == len(decoded) and all(np.array_equal(a, b) for a, b in zip(back, decoded))
    out, runs = os.path.join(tmp, "made.jsonl"), os.path.join(tmp, "runs.jsonl")
    from ntc import metrics
    rows = [{"psnr_all": metrics.psnr(ref[k], decoded[k])} for k in range(6)]
    name = "rtxntc_m0_b3.75_seed1"
    with open(runs, "w") as f:
        int8 = {"mips": [{"psnr_all": r["psnr_all"] + 1} for r in rows]}           # not the decode of the fake folder
        f.write(json.dumps({"run_id": "i0001", "name": name, "requested_bpp": 3.75, "seed": 1, "bpp": 4.0, "bytes": 1,
                            "file_bytes": 2, "training_steps": 100000, "mips": rows, "int8": int8}) + "\n")
    quiet = sys.stdout
    with open(os.path.join(tmp, "stdout.txt"), "w") as sys.stdout:
        try:
            for i in range(8):
                rtxntc_mips.score_folder(folder, "m%d" % i, "FP8", ref, name if i == 0 else name.replace("m0", "m%d" % i),
                                         runs if i == 0 else None, out)
            assert rtxntc_mips.score_folder(folder, "m0", "FP8", ref, name, runs, out) is None   # not made two times
            try:
                rtxntc_mips.score_folder(folder, "m0", "INT8", ref, name, runs, out)
                wrong_folder_seen = False
            except AssertionError:
                wrong_folder_seen = True
        finally:
            sys.stdout = quiet
    records = rtxntc_mips.read_lines(out)
    assert wrong_folder_seen and len(records) == 8 and records[0]["compare_run_id"] == "i0001" and records[0]["bpp"] == 4.0
    made = mf.stored(decoded[0])
    assert abs(records[0]["levels"][2]["gain"] - (metrics.psnr(ref[2], made[2]) - metrics.psnr(ref[2], decoded[2]))) < 1e-12
    text = rtxntc_mips.report_text(records[1:], os.path.join(tmp, "made.json"))
    assert "no YES or NO" in text and "v3c, from made.json" in text and "for information): " in text
    text = rtxntc_mips.report_text([dict(r, requested_bpp=3.75) for r in records], os.path.join(tmp, "absent.json"))
    assert "asked 3.75 bpp, FP8 weights" in text and "for information): " in text and "nothing is next to" in text
    rates, levels = rtxntc_mips.RULE_RATES, rtxntc_mips.RULE_LEVELS
    up = {(b, k): 0.01 for b in rates for k in levels}
    assert rtxntc_mips.rtxntc_word(up) == "HOLDS"
    assert rtxntc_mips.rtxntc_word(dict(up, **{})) == "HOLDS" and rtxntc_mips.rtxntc_word({**up, (5.0, 2): 0.0}) == "PART"
    gone = {**up, (3.75, 4): 0.0, (3.75, 5): -1.0, (5.0, 4): -1.0, (5.0, 5): 0.0}
    assert rtxntc_mips.rtxntc_word(gone) == "GONE" and rtxntc_mips.rtxntc_word({**gone, (3.75, 4): 0.01}) == "PART"
    side = lambda own, made: {"levels": [{"own_psnr": own + k, "made_psnr": made + k} for k in range(6)]}  # noqa: E731
    ours = {"m%d" % i: side(40.0 + i, 42.0 + i) for i in range(8)}
    fake = [dict(side(30.0 + i, 41.0 + i), material="m%d" % i, weights=w, requested_bpp=b) for i in range(8) for b in rates for w in ("INT8", "FP8")]
    diff = rtxntc_mips.against_v3c(fake, ours, "INT8", 5.0, "own_psnr", "made_psnr")
    assert all(abs(v + 1.0) < 1e-9 for t in diff.values() for v in t.values())
    assert rtxntc_mips.rule_text(fake, ours).startswith("THE WORD FOR RTXNTC: GONE")
    try:
        rtxntc_mips.rule_text(fake[1:], ours)
        raise SystemExit("a missing record was accepted")
    except AssertionError:
        pass
    print("ok   the word for RTXNTC at its limits, the sign of the figure, and a missing record is refused")
    print("ok   rtxntc_mips on a fake folder: palette PNG read from the red channel, records, the folder check, the report")


def no_torch():
    code = ("import sys; sys.path[:0] = [%r, %r]; import ntc.mip_filters, rtxntc_mips; print('torch' in sys.modules)"
            % (ROOT, os.path.join(ROOT, "scripts")))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False", out
    print("ok   importing ntc/mip_filters.py and scripts/rtxntc_mips.py does not import torch")


if __name__ == "__main__":
    stored_is_build_mips()
    light_filter()
    word()
    no_torch()
    with tempfile.TemporaryDirectory() as tmp:
        whole_path(tmp)
        rtxntc(tmp)
    p43_mips.selftest()
    print("all tests passed")
