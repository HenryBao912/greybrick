"""Tests of ntc/avif.py, the AVIF path of P42. Made-up data and one pilot material only, never one of the eight.

The tests of the search loop of experiments/p42_avif.py use a FAKE encoder (made-up curves of bytes and error, no avifenc)
with the real job functions and the real solve() and best_mix() of scripts/avif_report.py.

Run from the repo root: python tests/test_avif.py            all tests
                        python tests/test_avif.py search     only the tests of the loop (no avifenc)
"""
import contextlib
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path[:0] = [".", "experiments", "scripts"]
import avif_report as report  # noqa: E402
import p42_avif as p42  # noqa: E402

from ntc import avif, metrics  # noqa: E402
from ntc.data import load_material  # noqa: E402

PILOT = "textures/acg_ground092b/material.json"
os.makedirs("runs_cache", exist_ok=True)


def made_up(rng, h=70, w=66):
    """Smooth ramps plus noise, with the extreme values in it; odd and non-square sizes are covered by the callers."""
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([x * 255 / (w - 1), y * 255 / (h - 1), (x + y) * 127 / (w + h)], -1) + rng.normal(0, 12, (h, w, 3))
    a = np.clip(np.round(a), 0, 255).astype(np.uint8)
    a[0, :8] = [[r, g, b] for r in (0, 255) for g in (0, 255) for b in (0, 255)]
    return a


def test_planes():
    a = np.random.default_rng(1).integers(0, 256, (256, 256, 3), np.uint8)
    for depth in (8, 10):
        g = np.arange(256, dtype=np.uint8).reshape(16, 16)
        assert np.array_equal(avif.planes_to_rgb(avif.rgb_to_planes(g, None, depth), None, depth), g)
        for matrix in (0, 1, 6, 8):
            back = avif.planes_to_rgb(avif.rgb_to_planes(a, matrix, depth), matrix, depth)
            p = metrics.psnr(a, back)
            print("  planes alone, random colors: matrix %d depth %2d  PSNR %.2f dB, largest step %d" % (matrix, depth, p, np.abs(a.astype(int) - back).max()))
            assert p > (48 if depth == 8 else 58) and (matrix != 0 or np.array_equal(a, back))


def test_lossless(d):
    a = made_up(np.random.default_rng(2), 71, 65)
    for depth in (8, 10):
        p = os.path.join(d, "g%d.avif" % depth)
        avif.encode(a[..., 0], p, 100, depth, 6)
        assert np.array_equal(avif.decode(p), a[..., 0]), "gray %d bit at quality 100 is not exact" % depth
    p = os.path.join(d, "c.avif")
    avif.encode(a, p, 100, 8, 6, matrix=0)
    assert np.array_equal(avif.decode(p), a), "8-bit identity color at quality 100 is not exact"
    print("  quality 100: gray 8 and 10 bit and 8-bit identity color come back with every value equal")


def test_pillow(d):
    """An independent reader opens each kind of file. A gray one is within 1 step of decode()."""
    a = made_up(np.random.default_rng(3))
    kinds = [("gray", a[..., 1], depth, None) for depth in (8, 10)] + [("color", a, depth, m) for depth in (8, 10) for m in (0, 1, 6, 8)]
    for name, img, depth, matrix in kinds:
        p = os.path.join(d, "p.avif")
        avif.encode(img, p, 85, depth, 6, matrix=matrix)
        ours = avif.decode(p)
        theirs = np.asarray(Image.open(p).convert("RGB"), np.uint8)
        theirs = theirs[..., 0] if name == "gray" else theirs
        diff = np.abs(ours.astype(int) - theirs.astype(int))
        print("  Pillow against decode(): %-5s depth %2d matrix %-4s largest step %d, mean %.3f; decode against the source %.2f dB" % (
            name, depth, matrix, diff.max(), diff.mean(), metrics.psnr(img, ours)))
        assert ours.shape == img.shape
        # Color: libavif's own conversion may round in another way; a wrong matrix or channel order would give large steps.
        assert diff.max() <= (1 if name == "gray" else 3)


def test_three_plane_tunes(d):
    a = made_up(np.random.default_rng(4))
    p = os.path.join(d, "t.avif")
    for tune in ("psnr", "ssim", "iq"):
        for img in (a, a[..., 0]):
            for depth in (8, 10):
                avif.encode(img, p, 60, depth, 4, tune=tune)
                assert avif.decode(p).shape == img.shape
    avif.encode(a, p, 60, 10, 4, extra=("enable-chroma-deltaq=1",))
    try:
        avif.encode(a, p, 60, 10, 4, extra=("no-such-option=1",))
    except RuntimeError:
        print("  every tune encodes; an unknown -a option fails")
    else:
        raise AssertionError("an unknown option did not fail")


def test_steps(d):
    """How many different files do the qualities give? The rule says 64 steps of the quantizer."""
    crop = load_material(PILOT)[0][768:1280, 768:1280]

    def steps(img, depth, tune):
        def one(q):
            p = os.path.join(d, "s%d.avif" % q)
            avif.encode(img, p, q, depth, 6, tune=tune)
            b = open(p, "rb").read()
            os.remove(p)
            return len(b), hashlib.md5(b).hexdigest()

        qs = range(100 if tune == "iq" else 101)
        with ThreadPoolExecutor(12) as pool:
            got = list(pool.map(one, qs))
        firsts = [q for q in qs if q == 0 or got[q][1] != got[q - 1][1]]
        assert len(firsts) == len({h for _, h in got}), "one file comes from two separate runs of qualities"
        print("  %-10s depth %2d tune %-4s: %d qualities give %d different sizes and %d different files" % (
            "gray" if img.ndim == 2 else "color", depth, tune, len(qs), len({n for n, _ in got}), len(firsts)))
        return firsts

    for img, depth in ((crop[..., 3], 8), (crop[..., 3], 10), (crop[..., 0:3], 10)):
        for tune in ("psnr", "ssim", "iq"):
            assert steps(img, depth, tune) == avif.qualities(tune), "ntc/avif.py has a different list of steps"


# ---- the search loop, with a fake encoder ------------------------------------------------------------------------------
@contextlib.contextmanager
def patched(*changes):
    """(object, name, value) for the time of the block."""
    old = [(o, n, getattr(o, n)) for o, n, _ in changes]
    for o, n, v in changes:
        setattr(o, n, v)
    try:
        yield
    finally:
        for o, n, v in old:
            setattr(o, n, v)


def draw(*what):
    """A fixed number in [0, 1) for a name."""
    return int(hashlib.md5(repr(what).encode()).hexdigest()[:12], 16) / 16.0 ** 12


def smooth_curves(material, stream, s):
    """Made-up (bytes, sse): more quality costs more and errs less. Each variant has its own factors, so the choice moves."""
    k = avif.QUALITIES.index(s["quality"])
    variant = (material, stream, s["depth"], s["matrix"], s["tune"], s["speed"], tuple(s["extra"]))
    scale = 3 if stream in ("color", "normal") else 1
    size = scale * (60 + 9 * k ** 1.7) * (0.8 + 0.4 * draw("b", variant)) * (1 + 0.1 * draw("bq", variant, k))
    error = scale * 40000 * math.exp(-0.28 * k) * (0.6 + 0.8 * draw("e", variant)) * (1 + 0.15 * draw("eq", variant, k))
    return int(size), int(error)


class Fake:
    """The run of p42 in a temporary folder with a fake encoder. `stop` lets that many jobs finish; then every job fails."""

    def __init__(self, folder, curves, targets, materials=("m1", "m2")):
        self.folder, self.curves, self.targets, self.materials = folder, curves, targets, list(materials)
        os.makedirs(folder)
        self.runs, self.rounds = os.path.join(folder, "runs.jsonl"), os.path.join(folder, "rounds.jsonl")
        self.left, self.lock = None, threading.Lock()

    def encode(self, job):
        material, stream, s = job
        with self.lock:
            if self.left is not None:
                if self.left == 0:
                    raise InterruptedError("stopped by the test")
                self.left -= 1
        size, error = self.curves(material, stream, s)
        path = p42.file_of(material, stream, s)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write((repr(p42.key_of(*job)).encode() * (size // 20 + 1))[:size])
        return {"material": material, "resolution": 64, "stream": stream, **s, "bytes": size, "sse": error, "seconds": 0.0,
                "file": path, "sha256": p42.sha256_of(path)}

    @contextlib.contextmanager
    def world(self):
        pair = types.SimpleNamespace(save=lambda: None, table=lambda o: lambda i, j: int(
            (o["nx"][i]["sse"] + o["ny"][j]["sse"]) * 0.3 * draw("z", o["nx"][i]["file"].split("/")[-2:], o["ny"][j]["file"].split("/")[-2:])))
        with patched((p42, "CACHE", os.path.join(self.folder, "cache")), (p42, "POOL", ThreadPoolExecutor), (p42, "WORKERS", 4),
                     (p42, "one_job", self.encode), (avif, "version", lambda: "fake 1"), (report, "RUNS", self.runs),
                     (report, "reference", lambda m: np.zeros((64, 64, 8), np.uint8)), (report, "pairs_of", lambda m, ref: pair)):
            yield

    def run(self, stop=None, **kw):
        self.left = stop
        with self.world(), contextlib.redirect_stdout(io.StringIO()):
            try:
                p42.run(self.materials, runs=self.runs, targets=self.targets, rounds=self.rounds, checks=kw.get("checks", False))
            except RuntimeError as e:
                assert stop is not None and "stopped by the test" in str(e), e
                return False
        return True

    def outcome(self):
        """What the report gets: the rounds file, every job with its numbers, and the chosen mix of every layout and target."""
        with self.world():
            chosen = {m: [(r["target"], r["layout"], {k: mix and sorted((s, p42.key_of(m, s, c)) for s, c in mix["choice"].items())
                                                       for k, mix in r["layouts"].items()}) for r in report.solve(m, self.targets)]
                      for m in self.materials}
        records = sorted((p42.key_of(r["material"], r["stream"], r), r["bytes"], r["sse"], r["sha256"]) for r in p42.lines(self.runs))
        return open(self.rounds).read(), records, chosen


SHORT = avif.QUALITIES[::3] if avif.QUALITIES[::3][-1] == 100 else avif.QUALITIES[::3] + [100]  # 23 steps: the loop in seconds
TARGETS = {"a": 1500, "b": 2600}


def test_settings():
    """The variants are the base and one change at a time; the full grid is every step of every stream at the base."""
    for stream, n in (("color", 5), ("normal", 4), ("nx", 4), ("ao", 4)):
        got = p42.settings_of(stream)
        base = (3, "psnr", ())
        assert len(got) == n and got[0] == base and all(sum(a != b for a, b in zip(v, base)) == 1 for v in got[1:])
    full = p42.full_jobs("m")
    assert len(full) == len({p42.key_of(*j) for j in full}) == 64 * (2 * 3 + 2 * 1 + 4 * 2) == 1024
    assert {(j[2]["speed"], j[2]["tune"], tuple(j[2]["extra"])) for j in full} == {(3, "psnr", ())}
    mix = {"choice": {"color": {"quality": 100}, "rough": {"quality": 0}}}
    other = {"choice": {"color": {"quality": avif.QUALITIES[20]}}}
    near = p42.steps_near([{"layouts": {"xy": mix, "normal": None}}, {"layouts": {"xy": None, "normal": other}}])
    assert near == {"color": avif.QUALITIES[17:24] + avif.QUALITIES[-4:], "rough": avif.QUALITIES[:4]}
    assert all(q < 100 or "deltaq" not in "".join(j[2]["extra"]) for q in near["color"] for j in p42.jobs_at("m", "color", q))
    print("  settings: one change at a time, 1024 jobs in the full grid of a material, steps within 3 of both layouts")


def far_curves(seed):
    """Two streams with uneven steps (color, rough); the others cost little and have no error."""
    rng = np.random.default_rng(seed)
    n = len(SHORT)
    out = {}
    for stream in ("color", "rough"):
        size = 100 + np.cumsum(rng.integers(1, 400, n))
        error = np.sort(rng.integers(0, 3000, n))[::-1]
        out[stream] = [(int(b), int(e)) for b, e in zip(size, error)]
    out.update({s: [(10 + k, 0) for k in range(n)] for s in ("nx", "ny", "ao", "normal")})
    return out


def old_search(c, target):
    """The search before the review (every 4th step, then the steps within 3 of the chosen one): {stream: step index}."""
    n = len(SHORT)
    have = {s: set(range(0, n, 4)) | {n - 1} for s in c}
    while True:
        options = {s: [{"bytes": c[s][k][0], "sse": c[s][k][1], "k": k} for k in sorted(have[s])] for s in c if s != "normal"}
        got = report.best_mix(options, lambda i, j: 0, target)["layouts"]["xy"]
        new = {s: set(range(max(0, r["k"] - 3), min(n, r["k"] + 4))) - have[s] for s, r in got["choice"].items()}
        if not any(new.values()):
            return got["bytes"], {s: r["k"] for s, r in got["choice"].items()}
        for s in new:
            have[s] |= new[s]


def test_far_step(d):
    """The counterexample of the review: the old search stops at a larger mix, and the better one needs a stream 5 steps away."""
    target = 1500
    for seed in range(5000):
        c = far_curves(seed)
        old_bytes, old = old_search(c, target)
        options = {s: [{"bytes": b, "sse": e, "k": k} for k, (b, e) in enumerate(v)] for s, v in c.items() if s != "normal"}
        best = report.best_mix(options, lambda i, j: 0, target)["layouts"]["xy"]
        away = max(abs(best["choice"][s]["k"] - old[s]) for s in ("color", "rough"))
        if best["bytes"] < old_bytes and away >= 5:
            break
    else:
        raise AssertionError("no counterexample found")

    def curves(material, stream, s):
        size, error = c[stream][SHORT.index(s["quality"])]
        base = s["speed"] == 3 and s["tune"] == "psnr" and not s["extra"] and s["depth"] == 8 and s["matrix"] in (None, 0)
        return size + (0 if base else 1) + (10 ** 6 if stream == "normal" else 0), error

    f = Fake(os.path.join(d, "far"), curves, {"a": target}, ["m1"])
    f.run()
    with f.world():
        got = report.solve("m1", {"a": target})[0]["layouts"]["xy"]
    assert got["bytes"] == best["bytes"], "the run found %d bytes, the best mix has %d" % (got["bytes"], best["bytes"])
    print("  far step (seed %d): the old search stops at %d bytes, the best mix has %d and is %d steps away; the run finds it"
          % (seed, old_bytes, best["bytes"], away))


def test_restarts(d, trials=60):
    """A run that was stopped (once or more, at any job) ends with the same rounds, jobs and choice."""
    whole = Fake(os.path.join(d, "whole"), smooth_curves, TARGETS)
    whole.run()
    text, records, chosen = whole.outcome()
    history = [json.loads(x) for x in text.splitlines()]
    with whole.world():
        sizes = [len(p42.required_jobs(history[:k])) for k in range(1, len(history))]
    assert len(records) == sizes[-1] and "end" in history[-1] and len(history) >= 4, "the made-up curves give too few rounds"
    rng = np.random.default_rng(5)
    stops = [0, 1] + [n - 1 for n in sizes] + sizes[:-1]  # the edges of the rounds, then any job
    stops += [int(rng.integers(len(records))) for _ in range(trials - len(stops))]
    for t, stop in enumerate(stops[:trials]):
        f = Fake(os.path.join(d, "r%d" % t), smooth_curves, TARGETS)
        assert not f.run(stop=stop)
        if t % 3 == 0:
            f.run(stop=int(rng.integers(1, 400)))  # a second stop of the same run, if so much is left
        if t % 2 and os.path.exists(f.runs):  # the order of the records must not matter (a pool finishes in any order)
            rows = open(f.runs).read().splitlines(True)
            rng.shuffle(rows)
            open(f.runs, "w").write("".join(rows))
        assert f.run()
        got = f.outcome()
        # The files are in the folder of the trial, so keys (not paths) are compared.
        assert got[0] == text, "stop %d: other rounds" % stop
        assert got[1] == records, "stop %d: other jobs" % stop
        assert got[2] == chosen, "stop %d: an other choice" % stop
    print("  restarts: %d stopped runs give the same rounds file (%d lines), the same %d jobs and the same choice" % (
        len(stops[:trials]), len(history), len(records)))


def test_refusals(d):
    f = Fake(os.path.join(d, "ref"), smooth_curves, TARGETS, ["m1"])
    f.run()
    good = open(f.runs).read()
    first = json.loads(good.splitlines()[0])

    def refused(what, extra_line, words):
        open(f.runs, "w").write(good + json.dumps(extra_line) + "\n")
        try:
            f.run()
        except SystemExit as e:
            assert words in str(e), "%s: %s" % (what, e)
        else:
            raise AssertionError("%s was not refused" % what)

    refused("an extra record", dict(first, speed=9), "no round asks for")
    refused("a duplicate with other bytes", dict(first, bytes=first["bytes"] + 1), "other bytes")
    refused("a duplicate with another error", dict(first, sse=first["sse"] + 1), "other bytes")
    refused("another tool version", dict(first, tool="fake 2"), "another tool")
    open(f.runs, "w").write(good + json.dumps(first) + "\n")
    assert f.run(), "an equal duplicate must pass"
    open(f.runs, "w").write(good)
    note, check = os.path.join(d, "note.json"), os.path.join(d, "check.json")
    with patched((p42, "NOTE_CHECK", note), (p42, "CHECKS", check)):
        for a, b, passes in ((None, None, False), (True, None, False), (True, False, False), (False, True, False), (True, True, True)):
            for path, field, value in ((note, "match", a), (check, "passed", b)):
                if value is not None:
                    json.dump({field: value}, open(path, "w"))
            try:
                f.run(checks=True)
                ok = True
            except SystemExit:
                ok = False
            assert ok == passes, (a, b)
    print("  refusals: an extra record, two records of one job that differ, another tool, and a run without checks 1, 2 and 6")


def test_search(d):
    test_settings()
    with patched((avif, "QUALITIES", SHORT)):
        test_far_step(d)
        test_restarts(d)
        test_refusals(d)


def main():
    print(avif.version())
    with tempfile.TemporaryDirectory(dir="runs_cache") as d:
        test_search(d)
        if sys.argv[1:] != ["search"]:
            test_planes()
            test_lossless(d)
            test_pillow(d)
            test_three_plane_tunes(d)
            test_steps(d)
    print("all AVIF tests passed")


if __name__ == "__main__":
    main()
