"""The exact search of scripts/avif_report.py against brute force, on made-up numbers. No AVIF of a material is made.

It covers: the search (random small cases, ties, no match, every mix a match, a target met exactly), the word of the
rule, the table of Z against rebuild_z, the error behind a recorded PSNR, and `note` and `report` from end to end on
tiny made-up maps in a temporary folder. It also times the search at its real size.
"""
import contextlib
import io
import itertools
import json
import os
import random
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import avif_report as A  # noqa: E402


def brute(options, table, target):
    """{layout: (bytes, error) or None}, every mix tried."""
    out = {}
    for layout, streams in A.LAYOUTS.items():
        best = None
        for i in itertools.product(*[range(len(options.get(s, []))) for s in streams]):
            sse = sum(options[s][k]["sse"] for s, k in zip(streams, i)) + (table[i[1]][i[2]] if layout == "xy" else 0)
            if sse <= target:
                found = (sum(options[s][k]["bytes"] for s, k in zip(streams, i)), sse)
                best = found if best is None or found < best else best
        out[layout] = best
    return out


def test_search_agrees_with_brute_force():
    rnd = random.Random(42)
    stats = dict.fromkeys(("cases", "no mix", "every mix", "exactly at the target", "pairs skipped", "xy wins", "normal wins",
                           "one layout empty", "same bytes, lower error wins", "full tie, xy"), 0)
    for trial in range(6000):
        span = rnd.choice([2, 4, 12, 1000, 10 ** 9])                    # a small span gives many ties
        options = {s: [{"bytes": rnd.randint(1, span), "sse": rnd.randint(0, span), "id": (s, k)} for k in range(rnd.randint(1, 4))]
                   for s in A.STREAMS}
        options["normal"] = [{"bytes": rnd.randint(1, 2 * span), "sse": rnd.randint(0, 2 * span), "id": ("normal", k)}
                             for k in range(rnd.randint(1, 5))]
        drop = rnd.choice([None] * 12 + ["normal", "nx", "ny", "color"])
        if drop:
            options[drop] = []
            if rnd.random() < 0.5:
                del options[drop]
        z_span = rnd.choice([0, span // 4, span, 3 * span])
        nx, ny = options.get("nx", []), options.get("ny", [])
        table = [[rnd.randint(0, z_span) for _ in ny] for _ in nx]
        low = sum(min((r["sse"] for r in options.get(s, [])), default=0) for s in ("color", "rough", "ao"))
        high = sum(max((r["sse"] for r in v), default=0) for v in options.values()) + z_span
        kind = trial % 4
        if kind == 0:
            target = rnd.randint(max(0, low - 3), high)
        elif kind == 1:
            target = low - 1                                            # no mix reaches it
        elif kind == 2:
            target = high                                               # every mix reaches it
        else:                                                           # the error of one mix, to the unit
            streams = A.LAYOUTS[rnd.choice(["xy", "normal"])]
            i = [rnd.randrange(max(1, len(options.get(s, [])))) for s in streams]
            target = sum(options[s][k]["sse"] for s, k in zip(streams, i) if options.get(s))
            target += table[i[1]][i[2]] if "nx" in streams and table and table[0] else 0
        asked = []
        got = A.best_mix(options, lambda i, j: asked.append((i, j)) or table[i][j], target)
        want = brute(options, table, target)
        assert len(asked) == len(set(asked)), trial
        stats["cases"] += 1
        stats["pairs skipped"] += len(nx) * len(ny) - len(asked)
        stats["one layout empty"] += drop in ("normal", "nx", "ny")
        for layout, mix in got["layouts"].items():
            assert (mix is None) == (want[layout] is None), (trial, layout, mix, want)
            if mix is None:
                continue
            assert (mix["bytes"], mix["sse"]) == want[layout], (trial, layout, mix, want)
            picked = mix["choice"]
            assert tuple(picked) == A.LAYOUTS[layout] and all(picked[s]["id"][0] == s for s in picked), trial
            extra = table[picked["nx"]["id"][1]][picked["ny"]["id"][1]] if layout == "xy" else 0
            assert sum(r["bytes"] for r in picked.values()) == mix["bytes"], trial
            assert sum(r["sse"] for r in picked.values()) + extra == mix["sse"], trial
        assert A.best_mix(options, table, target) == got, trial         # a table in place of a function
        a, b = want["xy"], want["normal"]
        if a is None and b is None:
            assert got["choice"] is None and got["layout"] is None and got["bytes"] is None, (trial, got)
            stats["no mix"] += 1
            continue
        winner = "xy" if b is None or (a is not None and a <= b) else "normal"
        assert got["layout"] == winner and (got["bytes"], got["sse"]) == want[winner], (trial, got, want)
        assert got["choice"] == got["layouts"][winner]["choice"], trial
        stats["%s wins" % winner] += 1
        stats["same bytes, lower error wins"] += bool(a and b and a[0] == b[0] and a[1] != b[1])
        stats["full tie, xy"] += a == b
        stats["every mix"] += kind == 2
        stats["exactly at the target"] += got["sse"] == target
    assert min(stats.values()) > 20, stats
    print("search: %s" % stats)


def test_word():
    assert A.word([1.0] * 8) == "LOST"
    assert A.word([0.5, 0.5, 0.5, 1.0, 1.0, 3, 3, 3]) == "LOST"         # the median is exactly 1.0
    assert A.word([1.2] * 8) == "HOLDS"                                 # the median is exactly 1.2
    assert A.word([1.19999] * 8) == "TIE"
    assert A.word([0.9, 0.9, 0.9, 1.3, 1.3, 1.3, 1.3, 1.3]) == "TIE"    # median 1.3, but only 5 above 1
    assert A.word([1.0, 1.0, 1.0, 1.4, 1.4, 1.4, 1.4, 1.4]) == "TIE"    # exactly 1.0 does not count as above 1
    assert A.word([1.0, 1.0, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4]) == "HOLDS"
    assert A.word([1.0001] * 8) == "TIE"
    assert A.word([0.1, 0.1, 0.1, 1.1, 1.3, 9, 9, 9]) == "TIE"          # the median is between the 4th and the 5th value


def test_z_table():
    x, y = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8), indexing="ij")
    want = A.rebuild_z(x, y)
    assert np.array_equal(A.Z_TABLE.take((x.astype(np.int32) << 8) | y), want)
    ref_z = np.random.default_rng(1).integers(0, 256, x.shape, np.uint8)
    assert A.pair_error(x, y, ref_z) == int(((want.astype(np.int64) - ref_z) ** 2).sum())


def test_sse_from_psnr():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 256, (64, 64, 8), np.uint8)
    for noise in (1, 2, 40, 256):
        b = np.clip(a.astype(int) + rng.integers(-noise, noise + 1, a.shape), 0, 255).astype(np.uint8)
        assert A.sse_of_psnr(A.metrics.psnr(a, b), a.size) == A.sse_of(a, b)
    assert A.sse_of_psnr(A.psnr_of(123456789, 2048 * 2048 * 8), 2048 * 2048 * 8) == 123456789
    try:
        A.sse_of_psnr(31.0, 2048 * 2048 * 8)
    except AssertionError:
        return
    raise AssertionError("a PSNR that no integer error gives must stop")


def test_completeness_and_check4():
    """unmade: a job with no record, or with a record and no file. check_lossless: the gray records at quality 100."""
    import p42_avif
    with tempfile.TemporaryDirectory() as tmp:
        here = os.path.join(tmp, "a.avif")
        open(here, "w").write("x")
        base = {"material": "m", "resolution": 64, "matrix": None, "tune": "psnr", "speed": 3, "extra": []}
        recs = [dict(base, stream=s, depth=d, quality=100, sse=0, file=here + s + str(d)) for s in ("nx", "ny", "rough", "ao") for d in (8, 10)]
        for r in recs:
            open(r["file"], "w").write("x")
        job = lambda q, **kw: ("m", "nx", dict({k: base[k] for k in ("matrix", "tune", "speed", "extra")}, depth=8, quality=q, **kw))  # noqa: E731
        old = A.RUNS, A.reference, A.jobs_near
        A.RUNS, A.reference = os.path.join(tmp, "runs.jsonl"), lambda m: np.zeros((64, 64, 8), np.uint8)
        try:
            write = lambda: open(A.RUNS, "w").write("".join(json.dumps(r) + "\n" for r in recs))  # noqa: E731
            write()
            A.jobs_near = lambda m, results: [job(100), job(97), job(100, speed=4), job(100, extra=["x=1"])]
            assert A.unmade("m", []) == A.jobs_near("m", [])[1:]
            assert p42_avif.key_of(*job(100)) == p42_avif.key_of("m", "nx", recs[0])
            os.remove(recs[0]["file"])                                   # a record with no file does not count
            assert A.unmade("m", [])[0] == job(100)
            open(recs[0]["file"], "w").write("x")
            assert A.check_lossless("m") == 8
            for bad in (dict(recs[3], sse=1), None):
                keep = recs[3]
                recs[3] = bad or dict(keep, quality=98)
                write()
                try:
                    A.check_lossless("m")
                    raise RuntimeError("check 4 passed")
                except AssertionError:
                    pass
                recs[3] = keep
        finally:
            A.RUNS, A.reference, A.jobs_near = old


def test_end_to_end():
    """`note` and then `report` on eight made-up materials of 64x64, with made-up 'AVIF' files (numpy arrays) for the
    strong setup and real Pillow files of the made-up maps for the note. FLIP runs for real. Nothing of the repo is read."""
    rng = np.random.default_rng(3)
    refs, fakes = {}, {}
    for k, m in enumerate(A.SC):
        base = rng.integers(60, 200, (8, 8, 8)).repeat(8, 0).repeat(8, 1)
        maps = np.clip(base + rng.integers(-9, 10, base.shape), 0, 255).astype(np.uint8)
        maps[..., 3:5] = np.clip(128 + rng.integers(-20, 21, (64, 64, 2)), 0, 255).astype(np.uint8)
        maps[..., 5] = A.rebuild_z(maps[..., 3], maps[..., 4])
        refs[m] = maps
    worse = lambda m: np.clip(refs[m].astype(int) + np.random.default_rng(4).integers(-5, 6, refs[m].shape), 0, 255).astype(np.uint8)  # noqa: E731
    record = lambda m, i: {"run_id": i, "bytes": 9000.0, "bpp": 9000 * 8 / 64 ** 2, "mips": [{"psnr_all": A.metrics.psnr(refs[m], worse(m))}]}  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        steps = [10, 20, 30, 40, 50, 100]
        runs = []
        for m in A.SC:
            for stream in A.STREAMS:
                source = refs[m][..., A.CHANNEL[stream]]
                for q, depth in itertools.product(steps, (8, 10)):
                    noise = 0 if q == 100 else (50 - q) // 8 + (depth == 8)
                    image = np.clip(source.astype(int) + rng.integers(-noise, noise + 1, source.shape), 0, 255).astype(np.uint8)
                    path = os.path.join(tmp, "%s_%s_%d_%d" % (m, stream, q, depth))
                    with open(path, "wb") as f:
                        f.write(b"x" * (100 * q + depth))
                    fakes[path] = image
                    runs.append({"material": m, "resolution": 64, "stream": stream, "quality": q, "depth": depth, "matrix": "bt709",
                                 "tune": "psnr", "speed": 1, "extra": [], "bytes": os.path.getsize(path), "sse": A.sse_of(source, image), "file": path})
        swap = {"RUNS": os.path.join(tmp, "runs.jsonl"), "CACHE": os.path.join(tmp, "p42"), "NOTE_CACHE": os.path.join(tmp, "note"),
                "NOTE_OUT": os.path.join(tmp, "note.json"), "OUT": os.path.join(tmp, "report.json"), "TABLE": os.path.join(tmp, "table.md"),
                "reference": lambda m: refs[m], "decode_file": lambda p: fakes[p],
                "jobs_near": lambda m, results: [(r["material"], r["stream"], r) for r in runs if r["material"] == m],
                "v3c_record": lambda m: record(m, "p"), "sc_record": lambda m: record(m, "c"),
                "v3c_maps": lambda m: (worse(m), A.metrics.psnr(refs[m], worse(m))),
                "basis_of": lambda m, r: {"bpp": 30.0, "ratio": 2.0, "bound": False}}
        open(swap["RUNS"], "w").write("".join(json.dumps(r) + "\n" for r in runs))
        old = {k: getattr(A, k) for k in swap}
        old_result, old_score, old_files = A.p39.result, A.v3c_score, A.check_files
        for k, v in swap.items():
            setattr(A, k, v)
        A.p39.result = lambda m: {"first": {"errors": [0.1] * 5, "down": 20.0}, "figure": 1.5, "match": True}

        def score(m, scene, ours):
            e = scene.errors(ours)
            return sum(e) / 5, e, sum(e) / 5
        A.v3c_score = score

        def files(m, result, ref):                                       # Pillow cannot open the made-up files: check 5 is below
            return A.chosen_maps(result["choice"], ref), {}
        A.check_files = files
        try:
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                A.note()
                assert not json.load(open(swap["NOTE_OUT"]))["match"]    # made-up maps cannot give the values of the note
                os.environ.pop("NOTE_EXPLAINED", None)
                try:
                    A.report()
                    raise RuntimeError("the report ran with a check 1 that does not match")
                except SystemExit as stop:
                    assert "NOTE_EXPLAINED" in str(stop)
                os.environ["NOTE_EXPLAINED"] = "made-up maps"
                A.jobs_near = lambda m, results: [(m, "nx", dict(runs[0], quality=77))]
                try:
                    A.report()
                    raise RuntimeError("the report ran with a job that is not made")
                except SystemExit as stop:
                    assert stop.code == 1 and not os.path.exists(swap["OUT"])
                A.jobs_near = swap["jobs_near"]
                A.report()
                os.environ.pop("NOTE_EXPLAINED")
            made = json.load(open(swap["OUT"]))
            for m in A.SC:
                for x in A.solve(m):                                     # a second solve reads the kept pair errors
                    assert x["layouts"]["xy"] and x["layouts"]["normal"]
                    for mix in x["layouts"].values():
                        maps = A.chosen_maps(mix["choice"], refs[m])
                        assert A.sse_of(refs[m], maps) == mix["sse"] <= x["target_sse"]
                        assert mix["bytes"] == sum(r["bytes"] for r in mix["choice"].values())
                    before = made["rows"][m][x["target"]]
                    assert (before["bytes"], before["sse"], before["choice"], before["layout"]) == (x["bytes"], x["sse"], x["choice"], x["layout"])
                hook = A.solve(m, {"own": x["target_sse"]})             # the test hook: no record of a codec file is read
                assert len(hook) == 1 and hook[0]["target"] == "own" and hook[0]["ratio"] is None and hook[0]["choice"] == x["choice"]
            assert "The word of the rule" in open(swap["TABLE"]).read() and made["word"] == A.word([r["v3c"]["ratio"] for r in made["rows"].values()])
            # check 5 as it is, on the real Pillow files of the note: it passes, and a wrong number of bytes stops it
            m = "acg_rock035"
            options = A.note_records(m, refs[m])
            choice = {s: options[s][-1] for s in A.LAYOUTS["xy"]}
            A.decode_file = A.pillow_decode
            maps = A.chosen_maps(choice, refs[m])
            result = {"choice": choice, "bytes": sum(r["bytes"] for r in choice.values()), "sse": A.sse_of(refs[m], maps)}
            old_files(m, result, refs[m])
            try:
                old_files(m, dict(result, bytes=result["bytes"] + 1), refs[m])
                raise RuntimeError("check 5 let a wrong size pass")
            except AssertionError:
                pass
        finally:
            for k, v in old.items():
                setattr(A, k, v)
            A.p39.result, A.v3c_score, A.check_files = old_result, old_score, old_files
    print("end to end: note and report ran on made-up maps")


def test_check5_on_real_avif_files():
    """Check 5 on files of ntc.avif (the strong setup) of a made-up material: Pillow opens them, gray is within 1 step."""
    from ntc import avif
    if not os.path.exists(avif.AVIFENC):
        print("    skipped: no tools/avif")
        return
    rng = np.random.default_rng(6)
    ref = np.clip(rng.integers(30, 220, (8, 8, 8)).repeat(8, 0).repeat(8, 1) + rng.integers(-20, 21, (64, 64, 8)), 0, 255).astype(np.uint8)
    ref[..., 5] = A.rebuild_z(ref[..., 3], ref[..., 4])
    seen = []
    with tempfile.TemporaryDirectory() as tmp:
        for depth, matrix, quality in itertools.product((8, 10), (0, 1, 6, 8), (30, 90)):
            files = {}
            for stream in A.STREAMS:
                path = os.path.join(tmp, "%s_%d_%d_%d.avif" % (stream, depth, matrix, quality))
                avif.encode(ref[..., A.CHANNEL[stream]], path, quality, depth, 8, matrix if stream in A.THREE_PLANES else None)
                files[stream] = {"file": path, "bytes": os.path.getsize(path)}
            for layout, streams in A.LAYOUTS.items():
                choice = {stream: files[stream] for stream in streams}
                maps = A.chosen_maps(choice, ref)
                result = {"choice": choice, "bytes": sum(r["bytes"] for r in choice.values()), "sse": A.sse_of(ref, maps)}
                steps = A.check_files("made up", result, ref)[1]
            seen.append((depth, matrix, quality, max(steps.values())))
    print("    Pillow against our decode on the three-plane streams, (depth, matrix, q, largest step): %s" % seen)


def time_it():
    rnd = np.random.default_rng(5)
    options = {}
    for s in A.LAYOUTS["xy"]:                                           # 130 records with curves as an encoder gives them
        q = np.linspace(0, 1, 130)
        size = (20000 * np.exp(3.5 * q) * rnd.uniform(0.97, 1.03, 130)).astype(int)
        sse = (8e8 * np.exp(-4.5 * q) * rnd.uniform(0.95, 1.05, 130)).astype(int)
        options[s] = [{"bytes": int(b), "sse": int(e)} for b, e in zip(size, sse)]
    ex, ey = (np.array([r["sse"] for r in options[s]]) for s in ("nx", "ny"))
    options["normal"] = [{"bytes": 2 * r["bytes"], "sse": 2 * r["sse"]} for r in options["nx"]]
    for share in (0.1, 1.0):
        table = ((ex[:, None] + ey[None, :]) * share * rnd.uniform(0.8, 1.2, (130, 130))).astype(np.int64)
        for target in (2 * 10 ** 8, 7 * 10 ** 8, 14 * 10 ** 8):
            asked = []
            t0 = time.time()
            got = A.best_mix(options, lambda i, j: asked.append(0) or table[i, j], target)
            print("timing: 130 records a stream, Z = %.1f of X+Y, target %d: %.3f s, %d of 16900 pairs asked, %s B" % (
                share, target, time.time() - t0, len(asked), got["bytes"]))
    x, y, z = (rnd.integers(0, 256, (2048, 2048), np.uint8) for _ in range(3))
    t0 = time.time()
    for _ in range(20):
        A.pair_error(x, y, z)
    print("timing: one pair error at 2048x2048: %.1f ms" % ((time.time() - t0) / 20 * 1000))


if __name__ == "__main__":
    for test in (test_search_agrees_with_brute_force, test_word, test_z_table, test_sse_from_psnr, test_completeness_and_check4,
                 test_end_to_end, test_check5_on_real_avif_files):
        t0 = time.time()
        test()
        print("ok  %s (%.1f s)" % (test.__name__, time.time() - t0))
    time_it()
