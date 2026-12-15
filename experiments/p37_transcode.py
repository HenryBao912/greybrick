"""P37: is codec A a download format for devices without its decoder at run time? The transcode against Basis Universal.

Why: one use of codec A needs no decoder in the renderer. The game downloads the codec A file, decodes it one time
(at install or at load), encodes the result to ASTC on the device, and renders plain ASTC. RTXNTC does not run on
Apple GPUs or phones, so there the rival for the size of a download is Basis Universal, which unpacks to ASTC with
no second compression. The repo has two halves of this question and not the whole:
  P15.1 (November)  the transcode of the FIRST recipe against plain ASTC: it never needs less GPU memory than ASTC of
                    the same quality, and the download is 1.33 times smaller if the GPU may hold 1.25 times the memory.
  P32 (7 Dec)       the FILE of v3 against Basis: Basis needs 2.20 times the size for the quality of the file. But
                    that quality is there only with codec A's decoder at run time.
This experiment joins them: the transcode of the main recipe (v3c) against Basis, at the same final quality on the
GPU and with the same limit on GPU memory. CPU only (astcenc, basisu), all on the Mac. No time is a result here.

What is made, for the eight development materials (their v3c files exist: out/p36c_<key>_v3c, seed 0, trained on one
RTX 4090 in P36c, records p0012 to p0035):
  transcode   the v3c file decoded with PyTorch (levels 0 to 5), each of the nine textures of P18 encoded with astcenc
              at the six block sizes, at three efforts: -fast, -thorough, -exhaustive. Scored against the uncompressed
              reference, as every number in the repo. Records: results/transcode_runs.jsonl.
  Basis       experiments/p32_basis.py as in P32 (XUASTC LDR, arithmetic profile, effort 6, qualities 0, 75, 50) on
              the six development materials that have no Basis records yet (Rock035 and Tiles101 have them).
  plain ASTC  the records of P18 (astcenc -exhaustive from the original).

THE RULE, written on 14 Dec 2026 before the first transcode record of v3c and before the six new Basis runs.
  For one material, one effort and one limit `cap` on GPU memory:
    A transcode mix R (a layout and a block size for each of its textures) has a final level-0 quality Q (PSNR over
    the eight channels) and a GPU memory (its exact ASTC chain bpp).
    M(Q) = the smallest plain ASTC chain (any layout, -exhaustive) that reaches Q. R is ALLOWED if its memory is at
    most cap x M(Q).
    The rival at Q = the smallest download that reaches Q with GPU memory at most cap x M(Q): the best Basis mix (five
    layouts, six block sizes, three qualities per texture, as in P32), or plain ASTC at M(Q) if that is smaller.
    ratio(R) = the rival's download / the size of the v3c file (both in chain bpp).
    The figure of the material is the LARGEST ratio over its allowed mixes: the developer picks the mix. This choice
    favors codec A. A material with no allowed mix has the figure 0.
  Primary outcome: cap 1.25, effort -thorough (a transcode at install time; P15.1 measured 3.7 s for a material on
  the laptop). The median of the figure over the eight materials, and the count of materials with a figure above 1:
    OPEN    median at least 1.5, and above 1 on at least 6 of 8. Then: the same test on held-out materials, and the
            transcode timed on the iPhone.
    SMALL   median from 1.2 to below 1.5. A gain, but it costs 25% more GPU memory and an encode on the device.
    CLOSED  median below 1.2. Codec A is not a download format without its decoder. No iPhone work for this path.
    (Added on 15 Dec 2026, after the result, from a cross review by Codex: the three lines above gave no word for a
    median of at least 1.5 with fewer than 6 of 8 above 1. The report code of the rule commit 106f0bc gives SMALL
    there. The case is not the result: the median is 1.19.)
  Also reported, whatever they show: caps 1.0, 1.5 and 2.0; efforts -fast and -exhaustive; the final quality below
  the direct decode of the file; and, as the upper limit, the file itself against Basis (the measure of P32).
  The limit of the result: development materials, one seed. They favor codec A, so CLOSED or SMALL here is a result,
  and OPEN here is only a reason for the held-out test. Quality is PSNR; the lossy step of Basis is made for a
  perceptual measure.

THE CHECK. Before a file is encoded, level 0 of its PyTorch decode is scored against the reference. It must be within
0.01 dB of the level 0 of the file's record (p00xx). The first layout of the plain ASTC mixes is checked against P13.5
by scripts/astc_layouts_report.py already.

WHAT I EXPECT (guesses, written before the run). Cap 1.0: no allowed mix on any material, as in P15.1. Cap 1.25 with
-thorough: median 1.0 to 1.35, so SMALL or CLOSED, and I think CLOSED is a little more likely. Cap 2.0: median 1.5 to
1.9. -fast against -thorough: 0.05 to 0.2 lower at the median. The file itself against Basis on these eight: Basis
needs 1.8 to 2.6 times the size.

Usage, from the repo root (Mac, needs PyTorch for `encode`):
  p37_transcode.py encode [FOLDER ...]   the transcode records (a record that is there is not made again)
  p37_transcode.py basis                 prints the commands for the six Basis runs
  p37_transcode.py report                the table and the lines of the rule; writes results/figures/transcode_table.md
Env: EFFORTS (default "-fast -thorough -exhaustive").
"""
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

KEYS = {"hutong_wall": "hutong2k", "acg_tiles101": "tiles101", "acg_ground054": "ground054", "acg_woodfloor051": "woodfloor051",
        "acg_fabric061": "fabric061", "acg_rock035": "rock035", "acg_bark012": "bark012", "standin_bricks": "standin2k"}
NAMES = {"hutong_wall": "Hutong wall", "standin_bricks": "Bricks059"}
HAVE_BASIS = ("acg_rock035", "acg_tiles101")
EFFORTS = os.environ.get("EFFORTS", "-fast -thorough -exhaustive").split()
OUT, POD_RUNS, TABLE = "results/transcode_runs.jsonl", "results/runs_pod.jsonl", "results/figures/transcode_table.md"
CAPS, PRIMARY = (1.0, 1.25, 1.5, 2.0), (1.25, "-thorough")
LIMITS = {"open": 1.5, "open_count": 6, "small": 1.2, "level0_same": 0.01}
lines = lambda path: [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []  # noqa: E731


def folder_of(material):
    return "out/p36c_%s_v3c" % KEYS[material]


def record_of(material):
    name = "p36c_%s_v3c" % KEYS[material]
    return [r for r in lines(POD_RUNS) if r.get("name") == name][-1]


def encode():
    import p18_astc_layouts as p18
    from v2_shader_bench import load
    from ntc import metrics
    from ntc.mips import build_mips
    from ntc.run import get_material
    done = {(r["material"], r["texture"], r["block"], r["quality"]) for r in lines(OUT)}
    for material in sys.argv[2:] or list(KEYS):
        todo = [(e, t, b) for e in EFFORTS for t in p18.TEXTURES for b in p18.BLOCKS if (material, t, b, e) not in done]
        if not todo:
            continue
        ref = build_mips(get_material("textures/%s/material.json" % material, None))
        model, rec = load(folder_of(material)), record_of(material)
        ours = [np.asarray(model.decode_level(k), np.uint8) for k in range(p18.LEVELS)]
        level0 = metrics.psnr(ref[0], ours[0])
        want = rec["mips"][0]["psnr_all"]
        print("%s: level 0 of the decode %.3f dB, the record %s has %.3f dB" % (material, level0, rec["run_id"], want), flush=True)
        assert abs(level0 - want) <= LIMITS["level0_same"], "the decode is not the decode of the record"
        for effort, texture, block in todo:
            p18.QUALITY = effort
            spec = p18.TEXTURES[texture]
            t0, bits, mse = time.time(), [], {}
            for k in range(p18.LEVELS):
                d, b = p18.roundtrip(spec[0](ours[k]), block, texture, "runs_cache/transcode_%s_%d/level%d" % (material, os.getpid(), k))
                bits.append(b)
                for name, v in spec[5](ref[k], d).items():          # the error is against the reference, not against our decode
                    mse.setdefault(name, []).append(v)
            with open(OUT, "a", newline="\n") as f:
                n = sum(1 for _ in open(OUT))
                f.write(json.dumps({"run_id": "t%05d" % (n + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "transcode",
                                    "material": material, "resolution": ref[0].shape[0], "texture": texture, "block": block, "quality": effort,
                                    "source": folder_of(material), "source_run": rec["run_id"], "source_level0": level0,
                                    "device": "cpu (astcenc %s)" % effort, "levels": p18.LEVELS, "bits": bits, "mse": mse,
                                    "seconds": time.time() - t0}) + "\n")
            print("t%05d %-16s %-11s %-13s %-6s %5.1f s" % (n + 1, material, effort, texture, block, time.time() - t0), flush=True)
        import shutil
        shutil.rmtree("runs_cache/transcode_%s_%d" % (material, os.getpid()), ignore_errors=True)


def basis():
    rest = [m for m in KEYS if m not in HAVE_BASIS]
    print("Three processes, two materials each (each writes its own record file, which scripts/basis_report.py reads):")
    for i in range(0, len(rest), 2):
        print("  PART=dev37_%d python experiments/p32_basis.py %s" % (i // 2, " ".join(rest[i:i + 2])))


# ---- the report -------------------------------------------------------------------------------------------------------
def trade(t_mixes, p_mixes, b_mixes, b_gpu, ours_bpp, cap):
    """The figure of one material for one effort and one cap: the best allowed transcode mix, or None."""
    import basis_report
    tq, tm = np.array([m["psnr"][0] for m in t_mixes]), np.array([m["chain_bpp"] for m in t_mixes])
    pq, pm = np.array([m["psnr"][0] for m in p_mixes]), np.array([m["chain_bpp"] for m in p_mixes])
    down, _, bq, labels, settings = b_mixes
    best = None
    for r in range(len(t_mixes)):
        reach = pq >= tq[r]
        if not reach.any():
            continue                                             # no plain ASTC mix reaches this quality: there is no M(Q)
        m_q = pm[reach].min()
        if tm[r] > cap * m_q + 1e-9:
            continue
        ok = (bq >= tq[r]) & (b_gpu <= cap * m_q + 1e-9)
        rival, rival_name, rival_gpu = m_q, "plain ASTC", m_q
        if ok.any():
            i = np.where(ok)[0][np.argmin(down[ok])]
            if down[i] < rival:
                rival, rival_name, rival_gpu = float(down[i]), "Basis " + basis_report.name_of(labels[i], settings), float(b_gpu[i])
        ratio = rival / ours_bpp
        if best is None or (ratio, tq[r]) > (best["ratio"], best["quality"]):
            best = {"ratio": float(ratio), "quality": float(tq[r]), "memory": float(tm[r]), "m_q": float(m_q), "cost": float(tm[r] / m_q),
                    "mix": "%s: %s" % (t_mixes[r]["layout"], " ".join(t_mixes[r]["mix"])), "rival": rival_name,
                    "rival_bpp": float(rival), "rival_gpu": float(rival_gpu)}
    return best


def report():
    import basis_report
    from astc_layouts_report import chain_bpp, med, mixes_of
    basis_recs, astc_recs = basis_report.load()
    trans = {}
    for r in lines(OUT):
        trans.setdefault(r["quality"], {})[(r["material"], r["texture"], r["block"])] = r
    rows, gaps = {}, []
    for material in KEYS:
        b_mixes = basis_report.basis_mixes(basis_recs, material)
        p_mixes = mixes_of(astc_recs, material)
        t_mixes = {e: mixes_of(trans.get(e, {}), material) for e in EFFORTS}
        if b_mixes is None or len(p_mixes) != 540 or any(len(t_mixes[e]) != 540 for e in EFFORTS):
            gaps.append("%s (Basis %s, plain ASTC %d of 540 mixes, transcode %s)" % (
                material, "complete" if b_mixes else "NOT complete", len(p_mixes), " ".join("%s %d" % (e, len(t_mixes[e])) for e in EFFORTS)))
            continue
        rec = record_of(material)
        size, bpp, level0 = rec["resolution"], rec["bpp"], rec["mips"][0]["psnr_all"]
        _, _, _, labels, settings = b_mixes
        b_gpu = np.array([chain_bpp([settings[i][0] for i in combo], size) for _, combo in labels])     # exact ASTC chain of each Basis mix
        row = {"bpp": bpp, "level0": level0, "run": rec["run_id"], "file": basis_report.against(b_mixes, bpp, level0)["need"],
               "plain": basis_report.astc_need(p_mixes, bpp, level0), "trade": {}}
        for e in EFFORTS:
            for cap in CAPS:
                row["trade"][(cap, e)] = trade(t_mixes[e], p_mixes, b_mixes, b_gpu, bpp, cap)
        rows[material] = row
    if gaps:
        print("NOT COMPLETE, nothing is written:\n  " + "\n  ".join(gaps))
        sys.exit(1)
    name = lambda m: NAMES.get(m, m.replace("acg_", "").capitalize())  # noqa: E731
    fig = lambda t: 0.0 if t is None else t["ratio"]  # noqa: E731
    out = ["# The transcode of codec A (v3c) against Basis Universal, eight development materials", "",
           "The v3c file is decoded one time and encoded to ASTC on the device. The rival is the smallest download (Basis Universal, or "
           "plain ASTC) that gives the same final level-0 quality on the GPU within the same limit on GPU memory. The limit `cap` is "
           "against the smallest plain ASTC chain of that quality. The figure of a material is the best ratio over its allowed mixes; "
           "0 means that no mix is allowed. The rule: the docstring of `experiments/p37_transcode.py`, written before the first record.", ""]
    for e in EFFORTS:
        out += ["## astcenc %s on the device%s" % (e, " (the primary effort)" if e == PRIMARY[1] else ""), "",
                "| material | " + " | ".join("cap %.2f" % c for c in CAPS) + " |", "|---|" + "---|" * len(CAPS)]
        for m, row in rows.items():
            cells = []
            for cap in CAPS:
                t = row["trade"][(cap, e)]
                cells.append("none" if t is None else "%.2fx at %.2fx memory, %.2f dB below the file" % (t["ratio"], t["cost"], row["level0"] - t["quality"]))
            out.append("| %s | " % name(m) + " | ".join(cells) + " |")
        out.append("| **median of the eight** | " + " | ".join("**%.2fx** (above 1 on %d)" % (
            med([fig(r["trade"][(cap, e)]) for r in rows.values()]), sum(fig(r["trade"][(cap, e)]) > 1 for r in rows.values())) for cap in CAPS) + " |")
        out.append("")
    figures = [fig(r["trade"][PRIMARY]) for r in rows.values()]
    median, above = med(figures), sum(f > 1 for f in figures)
    word = "OPEN" if median >= LIMITS["open"] and above >= LIMITS["open_count"] else "SMALL" if median >= LIMITS["small"] else "CLOSED"
    if median >= LIMITS["open"] and above < LIMITS["open_count"]:
        word = "SMALL"                                              # a median of 1.5 with fewer than 6 above 1 is not OPEN
    out += ["## The rule", "",
            "Primary outcome (cap %.2f, astcenc %s): the median figure is **%.2fx**, above 1 on %d of %d materials. The word of the rule: **%s**." % (
                PRIMARY[0], PRIMARY[1], median, above, len(rows), word), "",
            "## The primary outcome, material by material", "",
            "| material | v3c file: level 0, record | best allowed mix | its level 0 | its GPU memory | the rival | the rival's download | ratio |",
            "|---|---|---|---|---|---|---|---|"]
    for m, row in rows.items():
        t = row["trade"][PRIMARY]
        out.append("| %s | %.2f dB, %s | %s |" % (name(m), row["level0"], row["run"], "none | | | | | 0" if t is None else "%s | %.2f dB | %.2f bpp (%.2fx) | %s | %.2f bpp | %.2fx" % (
            t["mix"], t["quality"], t["memory"], t["cost"], t["rival"], t["rival_bpp"], t["ratio"])))
    file_ratios = [r["file"]["ratio"] for r in rows.values()]
    plain_ratios = [r["plain"]["ratio"] for r in rows.values()]
    out += ["", "## The upper limit: the file itself (with codec A's decoder at run time)", "",
            "Basis needs %.2fx to %.2fx the size of the v3c file for the level-0 quality of the file, median %.2fx%s. Plain ASTC needs %.2fx to %.2fx, median %.2fx." % (
                min(file_ratios), max(file_ratios), med(file_ratios),
                " (%d are lower bounds: no Basis mix reaches the quality)" % sum(r["file"]["bound"] for r in rows.values()) if any(r["file"]["bound"] for r in rows.values()) else "",
                min(plain_ratios), max(plain_ratios), med(plain_ratios)), "",
            "Limits: development materials and one seed, which favor codec A. The mix is chosen per material for every method. Quality is PSNR; "
            "the lossy step of Basis is made for a perceptual measure. The v3c file is %.3f chain bpp." % next(iter(rows.values()))["bpp"]]
    open(TABLE, "w", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"encode": encode, "basis": basis, "report": report}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
