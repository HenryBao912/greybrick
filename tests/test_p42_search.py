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


def test_check4_and_setting_order():
    """check_lossless on the gray records at quality 100; options_from gives one order, whatever the order of the file."""
    base = {"material": "m", "resolution": 64, "matrix": None, "tune": "psnr", "speed": 3, "extra": []}
    recs = [dict(base, stream=s, depth=d, quality=100, sse=0, file=s + str(d)) for s in ("nx", "ny", "rough", "ao") for d in (8, 10)]
    old = A.RUNS, A.reference
    with tempfile.TemporaryDirectory() as tmp:
        A.RUNS, A.reference = os.path.join(tmp, "runs.jsonl"), lambda m: np.zeros((64, 64, 8), np.uint8)
        try:
            write = lambda some: open(A.RUNS, "w").write("".join(json.dumps(r) + "\n" for r in some))  # noqa: E731
            write(recs)
            assert A.check_lossless("m") == 8
            for bad in (dict(recs[3], sse=1), dict(recs[3], quality=98)):
                write(recs[:3] + [bad] + recs[4:])
                try:
                    A.check_lossless("m")
                    raise RuntimeError("check 4 passed")
                except AssertionError:
                    pass
        finally:
            A.RUNS, A.reference = old
    many = [dict(base, stream="color", depth=d, quality=q, matrix=x, speed=v, extra=e, sse=1, file="%d%d%d%d%d" % (d, q, x, v, len(e)))
            for d in (8, 10) for q in (3, 50) for x in (1, 8) for v in (0, 3) for e in ([], ["a=1"])]
    want = A.options_from(many, "m", 64)["color"]
    for seed in range(5):
        shuffled = list(many)
        random.Random(seed).shuffle(shuffled)
        assert A.options_from(shuffled, "m", 64)["color"] == want


def stops(function, word):
    """The function must stop with exit code 1 and say `word`."""
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            function()
    except SystemExit as stop:
        text = said.getvalue() + str(stop.code)
        assert word in text, (word, text[:600])
        assert stop.code == 1 or isinstance(stop.code, str), stop.code
        return
    raise AssertionError("it did not stop: %s" % word)


def test_end_to_end():
    """`note`, the run of experiments/p42_avif.py with a made-up encoder, `report`, its stops, and `replay`, on eight
    made-up materials of 64x64. The job functions, the rounds, solve() and FLIP are the real ones. The made-up 'AVIF' files
    hold nothing: their images are in a dictionary. The note's files are real Pillow files of the made-up maps."""
    import p42_avif as P
    from ntc import avif
    rng = np.random.default_rng(3)
    refs, fakes = {}, {}
    for m in A.SC:
        base = rng.integers(60, 200, (8, 8, 8)).repeat(8, 0).repeat(8, 1)
        maps = np.clip(base + rng.integers(-9, 10, base.shape), 0, 255).astype(np.uint8)
        maps[..., 3:5] = np.clip(128 + rng.integers(-20, 21, (64, 64, 2)), 0, 255).astype(np.uint8)
        maps[..., 5] = A.rebuild_z(maps[..., 3], maps[..., 4])
        refs[m] = maps
    worse = lambda m: np.clip(refs[m].astype(int) + np.random.default_rng(4).integers(-5, 6, refs[m].shape), 0, 255).astype(np.uint8)  # noqa: E731
    record = lambda m, i: {"run_id": i, "bytes": 30000, "bpp": 30000 * 8 / 64 ** 2, "mips": [{"psnr_all": A.metrics.psnr(refs[m], worse(m))}]}  # noqa: E731
    tool = avif.version()
    with tempfile.TemporaryDirectory() as tmp:
        folder = lambda m: os.path.join(tmp, "v3c_" + m)  # noqa: E731
        for m in A.SC:
            os.makedirs(folder(m))
            for k, part in enumerate(("header.json", "latents.bin", "weights.bin", "weights_far.bin")):
                open(os.path.join(folder(m), part), "wb").write(part.encode() * (100 if k == 1 else 7))

        def encode_many(jobs, workers=1, out=None, prefix="av"):
            have = P.done_keys(P.lines(out))
            with open(out, "a") as log:
                for m, stream, s in jobs:
                    key = P.key_of(m, stream, s)
                    if key in have:
                        continue
                    source, q = refs[m][..., A.CHANNEL[stream]], s["quality"]
                    seed = abs(hash(key)) % 2 ** 32
                    noise = 0 if q == 100 else (100 - q) // 12 + (s["depth"] == 8)
                    image = np.clip(source.astype(int) + np.random.default_rng(seed).integers(-noise, noise + 1, source.shape),
                                    0, 255).astype(np.uint8)
                    path = os.path.join(tmp, "f%05d" % len(fakes))
                    open(path, "wb").write(path.encode().ljust(200 + 10 * q + s["depth"] + seed % 7, b"."))
                    fakes[path] = image
                    log.write(json.dumps(dict(s, run_id="av%05d" % (len(fakes)), material=m, resolution=64, stream=stream, file=path,
                                              bytes=os.path.getsize(path), sse=A.sse_of(source, image), sha256=A.sha_of(path),
                                              tool=tool, seconds=1.0, cpu_seconds=1.0, workers=1)) + "\n")

        swap = {k: os.path.join(tmp, v) for k, v in (("RUNS", "runs.jsonl"), ("ROUNDS", "rounds.jsonl"), ("CACHE", "p42"),
                ("NOTE_CACHE", "note"), ("NOTE_OUT", "note.json"), ("OUT", "report.json"), ("TABLE", "table.md"),
                ("REPLAY", "replay.json"), ("CHECKS", "checks.json"))}
        swap.update({"reference": lambda m: refs[m], "decode_file": lambda p: fakes[p], "v3c_folder": folder,
                     "v3c_record": lambda m: record(m, "p"), "sc_record": lambda m: record(m, "c"),
                     "v3c_maps": lambda m: (worse(m), A.metrics.psnr(refs[m], worse(m))),
                     "basis_of": lambda m, r: {"bpp": 30.0, "ratio": 2.0, "bound": False},
                     # Pillow cannot open the made-up files: check 5 runs on real files in the next test
                     "check_files": lambda m, mix, ref, target: (A.chosen_maps(mix["choice"], ref),
                                                                 {"color": {"step": 0, "psnr_loss": 0.0}})})

        def score(m, scene, ours):
            e = scene.errors(ours)
            return sum(e) / 5, e, sum(e) / 5
        swap["v3c_score"] = score
        old = {k: getattr(A, k) for k in swap}
        old_result, old_p = A.p39.result, (P.encode_many, P.CACHE, A.ROUNDS)
        for k, v in swap.items():
            setattr(A, k, v)
        A.p39.result = lambda m: {"first": {"errors": [0.1] * 5, "down": 20.0}, "figure": 1.5, "match": True}
        P.encode_many, P.CACHE = encode_many, swap["CACHE"]
        try:
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                A.note()
                P.run(list(A.SC), runs=swap["RUNS"], rounds=swap["ROUNDS"], checks=False)
            read = lambda path: open(path).read()  # noqa: E731
            put = lambda path, text: open(path, "w").write(text)  # noqa: E731
            runs, rounds = read(swap["RUNS"]), read(swap["ROUNDS"])
            records, history = [json.loads(x) for x in runs.splitlines()], rounds.splitlines()
            assert len(history) >= 3, "the made-up run has no round after the full grid"
            checked = {"passed": True, "materials": {m: {"folder_sha": A.folder_sha(m)} for m in A.SC}}
            put(swap["CHECKS"], json.dumps(checked))

            assert not json.load(open(swap["NOTE_OUT"]))["match"]      # made-up maps cannot give the values of the note
            os.environ.pop("NOTE_EXPLAINED", None)
            stops(A.report, "NOTE_EXPLAINED")
            os.environ["NOTE_EXPLAINED"] = "made-up maps"
            with contextlib.redirect_stdout(said):
                A.report()
            made = json.load(open(swap["OUT"]))
            for x in ("OUT", "TABLE", "REPLAY"):
                os.rename(swap[x], swap[x] + ".good")

            def refused(word, new_runs=runs, new_rounds=rounds):
                put(swap["RUNS"], new_runs)
                put(swap["ROUNDS"], new_rounds)
                stops(A.report, word)
                assert not any(os.path.exists(swap[x]) for x in ("OUT", "TABLE", "REPLAY")), word
                put(swap["RUNS"], runs)
                put(swap["ROUNDS"], rounds)

            text = lambda some: "".join(json.dumps(r) + "\n" for r in some)  # noqa: E731
            last = records[-1]
            refused("no record for the job", new_runs=text(records[1:]))             # a record of the full grid
            refused("no record for the job", new_runs=text(records[:-1]))            # and one of a later round
            refused("is not the line of round", new_rounds="\n".join(history[:1] + history[2:]) + "\n")
            refused("has no end line", new_rounds="\n".join(history[:-1]) + "\n")
            refused("is not a required job", new_runs=runs + text([dict(last, run_id="x1", speed=8)]))
            refused("one job with different results", new_runs=runs + text([dict(last, run_id="x2", sse=last["sse"] + 1)]))
            refused("made with another tool", new_runs=text(records[:-1] + [dict(last, tool="Version: 0")]))
            data = open(last["file"], "rb").read()
            for wrong, word in ((data + b".", "bytes, record"), (data[:-1] + b"!", "sha256 is not the one"), (None, "is not there")):
                os.remove(last["file"]) if wrong is None else open(last["file"], "wb").write(wrong)
                refused(word)
                open(last["file"], "wb").write(data)
            put(swap["CHECKS"], json.dumps({"passed": False}))
            refused("does not say that the checks passed")
            put(swap["CHECKS"], json.dumps(checked))
            header = os.path.join(folder("acg_rock035"), "header.json")
            was = read(header)
            put(header, was + " ")
            refused("is not the one that `check` passed")
            kept = json.load(open(os.path.join(swap["CACHE"], "targets.json")))["acg_rock035"]
            A.v3c_maps = lambda m: (refs[m], 99.0)                       # the cache is of the old folder: it is not trusted
            assert A.v3c_target("acg_rock035", refs["acg_rock035"]) == 0 and kept["sse"] > 0
            A.v3c_maps = swap["v3c_maps"]
            put(header, was)
            assert A.v3c_target("acg_rock035", refs["acg_rock035"]) == kept["sse"]

            # an identical copy of a record passes, and so does another order of the file, with the same report
            shuffled = records + [dict(last, run_id="x3", seconds=9.0)]
            random.Random(1).shuffle(shuffled)
            put(swap["RUNS"], text(shuffled))
            with contextlib.redirect_stdout(said):
                A.report()
            again = json.load(open(swap["OUT"]))
            copies = {"x3", last["run_id"]}                              # the two records of one job may stand for each other
            strip = lambda v: json.loads(json.dumps(v), object_hook=lambda d: {k: x for k, x in d.items() if not (  # noqa: E731
                k == "seconds" or (k == "run_id" and x in copies))})
            assert strip(again) == strip(made), "the order of the records changed the report"
            put(swap["RUNS"], runs)
            os.remove(swap["OUT"])
            os.rename(swap["OUT"] + ".good", swap["OUT"])
            os.rename(swap["REPLAY"] + ".good", swap["REPLAY"]) if not os.path.exists(swap["REPLAY"]) else os.replace(
                swap["REPLAY"] + ".good", swap["REPLAY"])

            assert "not a proof over every AVIF setting" in read(swap["TABLE"])
            assert made["word"] == A.word([r["v3c"]["ratio"] for r in made["rows"].values()])
            for m in A.SC:
                row = made["rows"][m]
                assert row["v3c"]["target_bytes"] == sum(os.path.getsize(os.path.join(folder(m), f)) for f in os.listdir(folder(m)))
                assert row["level0_only_bytes"] == A.LEVEL0_ONLY + os.path.getsize(os.path.join(folder(m), "header.json"))
                assert row["v3sc"]["target_bytes"] == 30000
                with contextlib.redirect_stdout(said):
                    solved = A.solve(m)
                for x in solved:
                    assert x["layouts"]["xy"] and x["layouts"]["normal"]
                    for mix in x["layouts"].values():
                        maps = A.chosen_maps(mix["choice"], refs[m])
                        assert A.sse_of(refs[m], maps) == mix["sse"] <= x["target_sse"]
                        assert mix["bytes"] == sum(r["bytes"] for r in mix["choice"].values())
                    assert (row[x["target"]]["bytes"], row[x["target"]]["choice"]) == (x["bytes"], x["choice"])
                hook = A.solve(m, {"own": solved[0]["target_sse"]})     # the test hook: no record of a codec file is read
                assert len(hook) == 1 and hook[0]["ratio"] is None and hook[0]["choice"] == solved[0]["choice"]

            # the final choices ask for something that no round asked for: with the full grid alone, the other speeds
            put(swap["ROUNDS"], history[0] + "\n")
            assert A.near_faults({m: A.solve(m) for m in list(A.SC)[:1]})
            put(swap["ROUNDS"], rounds)
            assert not A.near_faults({m: A.solve(m) for m in A.SC})

            # replay: no image, no .avif, no v3c file
            def nothing(*args):
                raise AssertionError("replay read a texture, a file of AVIF or a v3c file")
            for k in ("reference", "decode_file", "v3c_folder", "v3c_maps", "v3c_record", "sc_record"):
                setattr(A, k, nothing)
            for path in fakes:
                os.remove(path)
            with contextlib.redirect_stdout(said):
                A.replay()
            good, kept = read(swap["OUT"]), read(swap["REPLAY"])
            for change in (lambda r: r["rows"]["acg_rock035"]["v3c"].update(bytes=r["rows"]["acg_rock035"]["v3c"]["bytes"] + 1),
                           lambda r: r.update(word="NONE"),
                           lambda r: r["rows"]["acg_bark012"]["v3c_by_depth"].update({"8": 1})):
                bad = json.loads(good)
                change(bad)
                put(swap["OUT"], json.dumps(bad))
                stops(A.replay, "REPLAY FAILS")
            put(swap["OUT"], good)
            less = json.loads(kept)
            less["pairs"]["acg_rock035"] = []
            put(swap["REPLAY"], json.dumps(less))
            stops(A.replay, "which is not in")
        finally:
            os.environ.pop("NOTE_EXPLAINED", None)
            for k, v in old.items():
                setattr(A, k, v)
            A.p39.result = old_result
            P.encode_many, P.CACHE, A.ROUNDS = old_p
    print("    end to end: %d made-up records, %d rounds" % (len(records), len(history) - 1))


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
                steps = A.check_files("made up", result, ref, result["sse"])[1]
                for wrong, target in ((dict(result, sse=result["sse"] - 1), result["sse"]),
                                      (dict(result, sse=result["sse"] + 1), result["sse"] + 1), (result, result["sse"] - 1)):
                    try:
                        A.check_files("made up", wrong, ref, target)
                        raise RuntimeError("check 5 let an error pass that is wrong by one")
                    except AssertionError:
                        pass
            seen.append((depth, matrix, quality, max(v["step"] for v in steps.values())))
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
    for test in (test_search_agrees_with_brute_force, test_word, test_z_table, test_sse_from_psnr, test_check4_and_setting_order,
                 test_end_to_end, test_check5_on_real_avif_files):
        t0 = time.time()
        test()
        print("ok  %s (%.1f s)" % (test.__name__, time.time() - t0))
    time_it()
