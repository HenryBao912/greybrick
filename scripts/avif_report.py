"""P42: the exact search over the AVIF encodes, the remake of the note, and the report. The rule: experiments/p42_avif.py.

Usage, from the repo root:
  avif_report.py check    checks 2 and 6 on the eight v3c files, and that level 0 reads only the first grids and the near
                          decoder; writes results/avif_checks.json, which the report needs
  avif_report.py note     check 1: the setup of the note of 15 Dec 2026 again (Pillow), writes results/avif_note_check.json
  avif_report.py report   runs only when every material is complete; writes results/avif_report.json and results/figures/avif_table.md
                          (it stops if check 1 did not match; NOTE_EXPLAINED="one line" gives the cause and lets it run)
                          and results/avif_replay.json (the targets and every pair error that the search asked for)
  avif_report.py replay   the choices, the bytes, the ratios and the word again from the two JSONL files and the replay
                          file alone (no .avif, no texture, no v3c file); stops if one number differs from the report
Reads results/avif_runs.jsonl (experiments/p42_avif.py). All errors are exact integers: sums of squared 8-bit differences.
"""
import functools
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
sys.path.insert(0, HERE)

import p37_transcode as p37                                          # noqa: E402
import p39_flip as p39                                               # noqa: E402
from astc_layouts_report import mean, med                            # noqa: E402
from ntc import metrics                                              # noqa: E402
from p18_astc_layouts import rebuild_z                               # noqa: E402

# The two ways to store the normal. "xy": two gray images, Z is rebuilt. "normal": one image of three planes, nothing is
# rebuilt. "xy" comes first: it wins if both need the same bytes with the same error.
LAYOUTS = {"xy": ("color", "nx", "ny", "rough", "ao"), "normal": ("color", "normal", "rough", "ao")}
STREAMS = ("color", "nx", "ny", "normal", "rough", "ao")
THREE_PLANES = ("color", "normal")
CHANNEL = {"color": slice(0, 3), "nx": 3, "ny": 4, "normal": slice(3, 6), "rough": 6, "ao": 7}
RUNS, CACHE, NOTE_CACHE = "results/avif_runs.jsonl", "runs_cache/p42", "runs_cache/p42_note"
NOTE_OUT, OUT, TABLE = "results/avif_note_check.json", "results/avif_report.json", "results/figures/avif_table.md"
SC_RUNS = "results/runs_pc.jsonl"
ROUNDS, REPLAY, CHECKS = "results/avif_rounds.jsonl", "results/avif_replay.json", "results/avif_checks.json"
# The v3c download is every file that its reader needs; the header counts, as AVIF pays for its containers.
V3C_FILES = ("header.json", "latents.bin", "weights.bin", "weights_far.bin", "range.bin")
# What two records of one job may differ in and still be the same result.
RUN_ONLY = ("run_id", "time", "seconds", "cpu_seconds", "workers")
SC = {"acg_tiles101": "c0524", "acg_rock035": "c0527", "hutong_wall": "c0530", "acg_ground054": "c0531",
      "acg_woodfloor051": "c0532", "acg_fabric061": "c0533", "acg_bark012": "c0534", "standin_bricks": "c0535"}
LEVEL0_ONLY = 2113840                                                 # the first grid of each layer and weights.bin, no header
NOTE_QUALITIES = (15, 25, 35, 45, 55, 65, 75, 85, 90, 95, 100)
NOTE_VALUES = {"acg_tiles101": (85, 55, 55, 75, 55), "acg_rock035": (45, 65, 65, 35, 15), "hutong_wall": (55, 65, 65, 15, 45),
               "acg_ground054": (65, 55, 65, 45, 15), "acg_woodfloor051": (95, 45, 75, 65, 45), "acg_fabric061": (75, 65, 65, 35, 55),
               "acg_bark012": (65, 55, 45, 45, 35), "standin_bricks": (65, 55, 55, 45, 45)}
NOTE_MIB = {"avif": 18.49, "v3sc": 18.64, "basis": 37.43}
MIB = float(1 << 20)
lines = p39.lines


# ---- the exact search (pure) -------------------------------------------------------------------------------------------
def front(size, error):
    """Indices of the points that no other point beats on both numbers, by size. Of equal points the first stays."""
    order = np.lexsort((error, size))                                 # by size, then by error
    e = error[order]
    keep = np.ones(len(order), bool)
    keep[1:] = e[1:] < np.minimum.accumulate(e)[:-1]
    return order[keep]


def join(acc, records):
    """One more stream on a merged list (bytes, errors, picks): every sum, then only the points that nothing beats."""
    cb, cs, picks = acc
    size = np.array([r["bytes"] for r in records], np.int64)
    error = np.array([r["sse"] for r in records], np.int64)
    more = front(size, error)
    sb, se = (cb[:, None] + size[more][None, :]).ravel(), (cs[:, None] + error[more][None, :]).ravel()
    keep = front(sb, se)
    i, j = np.divmod(keep, len(more))
    return sb[keep], se[keep], np.column_stack([picks[i], more[j]])


def best_xy(options, rest, z_of, target_sse):
    """The best mix with nx and ny. rest: the merged list of color, roughness and AO."""
    cb, cs, picks = rest
    size = {s: np.array([r["bytes"] for r in options[s]], np.int64) for s in ("nx", "ny")}
    error = {s: np.array([r["sse"] for r in options[s]], np.int64) for s in ("nx", "ny")}
    # nx and ny are NOT thinned: the Z error belongs to the decoded images of the pair, so a record that is beaten on
    # bytes and error alone can still give the best mix.
    pb = (size["nx"][:, None] + size["ny"][None, :]).ravel()
    ps = (error["nx"][:, None] + error["ny"][None, :]).ravel()
    # cs falls along the list, so the first k with cs[k] <= slack is the smallest rest that fits.
    k = np.searchsorted(-cs, ps - target_sse, "left")
    # The Z error is not negative. So a pair with no k here has none with Z, and bytes + cb[k] here is a lower bound of
    # the bytes of every mix with this pair. The pairs go by that bound; when it passes the best bytes, no later pair can
    # be in the best mix (also not by the tie rule, which needs equal bytes). Those pairs are never decoded.
    alive = np.where(k < len(cb))[0]
    bound = pb[alive] + cb[k[alive]]
    order = np.argsort(bound, kind="stable")
    best = None
    for at, low in zip(alive[order].tolist(), bound[order].tolist()):
        if best is not None and low > best[0]:
            break
        i, j = divmod(at, len(options["ny"]))
        z = int(z_of(i, j))
        assert z >= 0
        n = int(np.searchsorted(-cs, int(ps[at]) + z - target_sse, "left"))
        if n == len(cb):
            continue
        found = (int(pb[at] + cb[n]), int(ps[at] + z + cs[n]), i, j, n)
        if best is None or found[:2] < best[:2]:
            best = found
    if best is None:
        return None
    total, sse, i, j, n = best
    index = {"color": picks[n][0], "rough": picks[n][1], "ao": picks[n][2], "nx": i, "ny": j}
    return {"choice": {s: options[s][int(index[s])] for s in LAYOUTS["xy"]}, "bytes": total, "sse": sse}


def best_normal(options, rest, target_sse):
    """The best mix with the three-plane normal. No cross term, so it is one more stream on the merged list."""
    cb, cs, picks = join(rest, options["normal"])
    n = int(np.searchsorted(-cs, -target_sse, "left"))
    if n == len(cb):
        return None
    index = dict(zip(("color", "rough", "ao", "normal"), picks[n]))
    return {"choice": {s: options[s][int(index[s])] for s in LAYOUTS["normal"]}, "bytes": int(cb[n]), "sse": int(cs[n])}


def best_mix(options, pair_z, target_sse):
    """For each layout of the normal, the smallest sum of bytes of one record for each stream with a total error
    <= target_sse; equal bytes: the lower error.

    options: {stream: [{"bytes", "sse", ...}]}. pair_z: the Z error of (index in nx, index in ny), as a function or a table.
    Returns {"layouts": {"xy": mix or None, "normal": mix or None}, "layout", "choice", "bytes", "sse"}, the last four of
    the better layout (fewer bytes, then lower error, then "xy"), or None if neither reaches the target. A mix is
    {"choice": {stream: record}, "bytes", "sse"}.
    """
    z_of = pair_z if callable(pair_z) else lambda i, j: pair_z[i][j]
    mixes = dict.fromkeys(LAYOUTS)
    if all(options.get(s) for s in ("color", "rough", "ao")):
        # color, roughness and AO add up with no cross term, so a point of their merged list that another point beats on
        # both numbers can be replaced by that point in any mix. It is never needed.
        rest = (np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros((1, 0), np.int64))
        for s in ("color", "rough", "ao"):
            rest = join(rest, options[s])
        if options.get("nx") and options.get("ny"):
            mixes["xy"] = best_xy(options, rest, z_of, target_sse)
        if options.get("normal"):
            mixes["normal"] = best_normal(options, rest, target_sse)
    found = [k for k in LAYOUTS if mixes[k]]
    layout = min(found, key=lambda k: (mixes[k]["bytes"], mixes[k]["sse"])) if found else None   # of equals, min keeps the first
    best = mixes[layout] if layout else {"choice": None, "bytes": None, "sse": None}
    return dict(best, layouts=mixes, layout=layout)


# ---- errors and files --------------------------------------------------------------------------------------------------
def sse_of(a, b):
    d = a.astype(np.int32) - b.astype(np.int32)
    return int((d * d).sum(dtype=np.int64))


def sse_of_psnr(value, count):
    """The integer error behind a recorded PSNR. The records keep every digit, so it must be next to an integer."""
    exact = 10.0 ** (-value / 10.0) * 255.0 ** 2 * count
    assert abs(exact - round(exact)) < 1e-3, "a PSNR of %r is not of an integer error: %r" % (value, exact)
    return int(round(exact))


def psnr_of(sse, count):
    return metrics.psnr_from_mse(sse / (255.0 ** 2 * count))


_grid = np.arange(256, dtype=np.uint8)
Z_TABLE = rebuild_z(np.repeat(_grid, 256), np.tile(_grid, 256))       # Z of every (X, Y), at x * 256 + y


def pair_error(x, y, ref_z):
    return sse_of(Z_TABLE.take((x.astype(np.int32) << 8) | y), ref_z)


class PairZ:
    """The Z error of (nx record, ny record) from the decoded files, kept in a JSON file by the two file names."""

    def __init__(self, ref, path, decode):
        self.ref, self.path, self.decode = ref, path, decode
        self.kept = json.load(open(path)) if os.path.exists(path) else {}
        self.images, self.new, self.used = {}, 0, {}

    def table(self, options):
        """The pair_z of best_mix for these options."""
        return lambda i, j: self.error(options["nx"][i], options["ny"][j])

    def image(self, record, channel):
        if record["file"] not in self.images:
            image = self.decode(record["file"])
            got = sse_of(image, self.ref[..., channel])
            assert got == record["sse"], "%s decodes to an error of %d, its record has %d" % (record["file"], got, record["sse"])
            self.images[record["file"]] = image
        return self.images[record["file"]]

    def error(self, a, b):
        key = a["file"] + "|" + b["file"]
        of = [a["bytes"], a["sse"], a.get("sha256"), b["bytes"], b["sse"], b.get("sha256")]
        if key not in self.kept or self.kept[key][1:] != of:          # a file that was made again gets a new error
            self.kept[key] = [pair_error(self.image(a, 3), self.image(b, 4), self.ref[..., 5])] + of
            self.new += 1
            if self.new % 500 == 0:
                self.save()
        self.used[a.get("run_id"), b.get("run_id")] = self.kept[key][0]
        return self.kept[key][0]

    def save(self):
        if not self.new:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        json.dump(self.kept, open(self.path + ".tmp", "w"))
        os.replace(self.path + ".tmp", self.path)


# ---- the sources: the maps, the two codec files, the AVIF records ------------------------------------------------------
@functools.lru_cache(maxsize=1)                                        # building it takes seconds and a material is done in one piece
def reference(material):
    return p39.reference(material)[0]


def decode_file(path):
    from ntc import avif
    return avif.decode(path)


def v3c_record(material):
    return p37.record_of(material)


def sc_record(material):
    return [r for r in lines(SC_RUNS) if r["run_id"] == SC[material]][-1]


def v3c_maps(material):
    """(level 0 of the v3c decode, its PSNR); check 2 is inside decode_v3c."""
    return p39.decode_v3c(p37.folder_of(material), v3c_record(material), reference(material))


def v3c_folder(material):
    return p37.folder_of(material)


def v3c_files(material):
    folder = v3c_folder(material)
    return [os.path.join(folder, n) for n in V3C_FILES if os.path.exists(os.path.join(folder, n))]


def v3c_bytes(material):
    return sum(os.path.getsize(path) for path in v3c_files(material))


def level0_bytes(material):
    """What level 0 alone reads, and the header."""
    return LEVEL0_ONLY + os.path.getsize(os.path.join(v3c_folder(material), "header.json"))


def sha_of(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder_sha(material):
    return hashlib.sha256("".join("%s %s\n" % (os.path.basename(p), sha_of(p)) for p in v3c_files(material)).encode()).hexdigest()


def write_json(path, data, indent=1):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", newline="\n") as f:
        json.dump(data, f, indent=indent)
    os.replace(path + ".tmp", path)


def v3c_target(material, ref, ours=None):
    """The error of the real decode of the v3c file, kept with its record and with the content of its folder."""
    path, rec = os.path.join(CACHE, "targets.json"), v3c_record(material)
    kept = json.load(open(path)) if os.path.exists(path) else {}
    now = {"run_id": rec["run_id"], "folder_sha": folder_sha(material)}
    have = kept.get(material)
    same = have is not None and {k: have.get(k) for k in now} == now
    if same and ours is None:
        return have["sse"]
    sse = sse_of(ref, v3c_maps(material)[0] if ours is None else ours)
    if same:
        assert have["sse"] == sse, "%s: the decode has an error of %d, before it was %d" % (material, sse, have["sse"])
    kept[material] = dict(now, sse=sse)
    write_json(path, kept)
    return sse


def setting_key(r):
    """The order of the records in the search. Of equal results the first wins, so it must not depend on the file."""
    return (r["quality"], r["depth"], -1 if r["matrix"] is None else r["matrix"], r["tune"], r["speed"], tuple(r.get("extra", ())), r["file"])


def options_from(records, material, size):
    """The records of a material by stream, in the order of the setting. A file written two times counts once."""
    last = {r["file"]: r for r in records if r["material"] == material and r["resolution"] == size}
    return {s: sorted((r for r in last.values() if r["stream"] == s), key=setting_key) for s in STREAMS}


def options_of(material, size):
    return options_from(lines(RUNS), material, size)


def pairs_of(material, ref):
    return PairZ(ref, os.path.join(CACHE, material, "z_pairs.json"), decode_file)


def results_of(material, options, z_of, wanted, count):
    """One result for each (target, integer error, record id, bytes of our file). count: the 8-bit values of the material."""
    out = []
    for target, sse, record, size in wanted:
        got = best_mix(options, z_of, sse)
        found = got["choice"] is not None
        out.append(dict(got, material=material, target=target, target_sse=sse, target_psnr=psnr_of(sse, count), record=record,
                        target_bytes=size, psnr=psnr_of(got["sse"], count) if found else None,
                        ratio=got["bytes"] / size if found and size else None))
    return out


def solve(material, targets=None, pair=None):
    """For each target the best mix of each layout and the better one. targets: {name: integer error}, for a test of the
    loop on a material with no v3c file (then there is no record, no byte count and no ratio). Without it: v3c and v3sc."""
    ref = reference(material)
    options = options_of(material, ref.shape[0])
    pair = pair or pairs_of(material, ref)
    if targets is None:
        rec, sc = v3c_record(material), sc_record(material)
        wanted = [("v3c", v3c_target(material, ref), rec["run_id"], v3c_bytes(material)),
                  ("v3sc", sse_of_psnr(sc["mips"][0]["psnr_all"], ref.size), sc["run_id"], int(sc["bytes"]))]
    else:
        wanted = [(name, sse, None, None) for name, sse in targets.items()]
    out = results_of(material, options, pair.table(options), wanted, ref.size)
    pair.save()
    return out


def depth_bytes(options, table_of, target_sse):
    """The bytes of the best mix with only 8-bit files and with only 10-bit files: what the second depth gains."""
    out = {}
    for depth in (8, 10):
        some = {s: [r for r in v if r["depth"] == depth] for s, v in options.items()}
        out[str(depth)] = best_mix(some, table_of(some), target_sse)["bytes"]
    return out


# ---- is the run the run of the rule? -----------------------------------------------------------------------------------
def p42():
    import p42_avif
    return p42_avif


def key_of(material, stream, record):
    return p42().key_of(material, stream, record)


def required_jobs():
    """{key: job} of every round of the rounds file (experiments/p42_avif.py)."""
    return p42().required_jobs(p42().read_rounds(ROUNDS))


def tool_version():
    from ntc import avif
    return avif.version()


def stop_if(faults):
    if faults:
        more = "" if len(faults) <= 20 else "\n  ... and %d more" % (len(faults) - 20)
        print("THE REPORT STOPS, nothing is written (%d faults):\n  %s%s" % (len(faults), "\n  ".join(faults[:20]), more))
        sys.exit(1)


def rounds_faults():
    try:
        rounds = p42().read_rounds(ROUNDS)                             # line n is round n, the first is the full grid
    except SystemExit as fault:
        return [str(fault)]
    if not rounds or not rounds[-1].get("end"):
        return ["%s has no end line: the run is not finished" % ROUNDS]
    if set(rounds[0]["materials"]) != set(SC):
        return ["%s is not a run of the eight materials: %s" % (ROUNDS, " ".join(rounds[0]["materials"]))]
    return []


def record_faults(records, required):
    """Exactly one record (or identical copies) for each required job, and no other record."""
    faults, seen = [], {}
    for r in records:
        key = key_of(r["material"], r["stream"], r)
        same = {k: v for k, v in r.items() if k not in RUN_ONLY}
        if key not in required:
            faults.append("record %s is not a required job: %s" % (r["run_id"], key))
        elif key in seen and seen[key][1] != same:
            faults.append("records %s and %s are one job with different results" % (seen[key][0], r["run_id"]))
        seen.setdefault(key, (r["run_id"], same))
    faults += ["no record for the job %s" % (key,) for key in required if key not in seen]
    ids = [r["run_id"] for r in records]
    if len(set(ids)) != len(ids):
        faults.append("a run_id is in two records")
    return faults


def file_fault(r):
    if not os.path.exists(r["file"]):
        return "%s: the file of %s is not there" % (r["file"], r["run_id"])
    if os.path.getsize(r["file"]) != r["bytes"]:
        return "%s: %d bytes, record %s has %d" % (r["file"], os.path.getsize(r["file"]), r["run_id"], r["bytes"])
    if sha_of(r["file"]) != r.get("sha256"):
        return "%s: the sha256 is not the one of record %s" % (r["file"], r["run_id"])


def run_faults():
    """Everything about the rounds, the records and the files. Nothing is decoded."""
    faults = rounds_faults()
    if faults:
        return faults
    records = lines(RUNS)
    faults = record_faults(records, required_jobs())
    tool = tool_version()
    faults += ["record %s was made with another tool: %s" % (r["run_id"], r.get("tool")) for r in records if r.get("tool") != tool]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:                                # thousands of files
        faults += [f for f in pool.map(file_fault, records) if f]
    return faults


def near_faults(solved):
    """The final choices ask for no step outside the jobs that were required."""
    required = required_jobs()
    outside = [key_of(*job) for m, results in solved.items() for stream, steps in p42().steps_near(results).items()
               for q in steps for job in p42().jobs_at(m, stream, q)]
    outside = [k for k in outside if k not in required]
    return ["the final choices ask for %d jobs that were not required, the first: %s" % (len(outside), outside[0])] if outside else []


def check_lossless(material):
    """Check 4, from the records: at quality 100 (tune psnr) a gray stream comes back with every value equal."""
    records = [r for s, v in options_of(material, reference(material).shape[0]).items() if s not in THREE_PLANES
               for r in v if r["quality"] == 100 and r["tune"] == "psnr"]
    have = {(r["stream"], r["depth"]) for r in records}
    absent = [(s, d) for s in ("nx", "ny", "rough", "ao") for d in (8, 10) if (s, d) not in have]
    assert not absent, "%s: check 4 has no record at quality 100 for (stream, depth) %s" % (material, absent)
    wrong = [r["file"] for r in records if r["sse"] != 0]
    assert not wrong, "%s: check 4: not lossless: %s" % (material, wrong)
    return len(records)


# ---- check 1: the setup of the note ------------------------------------------------------------------------------------
def pillow_decode(path):
    from PIL import Image
    with Image.open(path) as image:
        gray = os.path.basename(path).split("_")[0] != "color"
        return np.asarray(image.convert("L" if gray else "RGB"), np.uint8)


def note_records(material, ref):
    """The 55 files of the note for one material. A file that is there is not made again."""
    from PIL import Image
    folder = os.path.join(NOTE_CACHE, material)
    os.makedirs(folder, exist_ok=True)
    options = {s: [] for s in LAYOUTS["xy"]}
    for stream in LAYOUTS["xy"]:                                       # the note stored X and Y
        source = np.ascontiguousarray(ref[..., CHANNEL[stream]])
        for q in NOTE_QUALITIES:
            path = os.path.join(folder, "%s_q%d.avif" % (stream, q))
            if not os.path.exists(path):
                Image.fromarray(source).save(path + ".tmp", format="AVIF", quality=q, speed=8, subsampling="4:4:4")
                os.replace(path + ".tmp", path)
            options[stream].append({"stream": stream, "quality": q, "bytes": os.path.getsize(path),
                                    "sse": sse_of(source, pillow_decode(path)), "file": path})
    return options


def basis_of(material, record):
    """The smallest Basis chain at the level-0 PSNR of a record (scripts/basis_report.py)."""
    import basis_report
    mixes = basis_report.basis_mixes(basis_report.load()[0], material)
    return basis_report.against(mixes, record["bpp"], record["mips"][0]["psnr_all"])["need"]


def note():
    import PIL
    assert PIL.__version__ == "13.0.0", "the note used Pillow 13.0.0, this is %s" % PIL.__version__
    rows = {}
    for material in SC:
        ref, rec = reference(material), sc_record(material)
        options = note_records(material, ref)
        pair = PairZ(ref, os.path.join(NOTE_CACHE, material, "z_pairs.json"), pillow_decode)
        got = best_mix(options, pair.table(options), sse_of_psnr(rec["mips"][0]["psnr_all"], ref.size))
        pair.save()
        assert got["choice"] is not None, "%s: no mix of the note's setup reaches v3sc" % material
        basis = basis_of(material, rec)
        rows[material] = {"record": rec["run_id"], "bytes": got["bytes"], "sse": got["sse"], "v3sc_bytes": int(rec["bytes"]),
                          "qualities": [got["choice"][s]["quality"] for s in LAYOUTS["xy"]], "note": list(NOTE_VALUES[material]),
                          "basis_bytes": basis["bpp"] * ref.shape[0] * ref.shape[1] / 8, "basis_bound": basis["bound"]}
        r = rows[material]
        print("%-18s %s  AVIF %8d B  qualities %s  note %s  %s" % (
            material, r["record"], r["bytes"], "/".join(map(str, r["qualities"])), "/".join(map(str, r["note"])),
            "same" if r["qualities"] == r["note"] else "DIFFERENT"), flush=True)
    total = {k: sum(r[key] for r in rows.values()) / MIB for k, key in (("avif", "bytes"), ("v3sc", "v3sc_bytes"), ("basis", "basis_bytes"))}
    match = all(r["qualities"] == r["note"] for r in rows.values()) and all(round(total[k], 2) == NOTE_MIB[k] for k in total)
    for k in total:
        print("%-5s %.4f MiB, the note %.2f MiB" % (k, total[k], NOTE_MIB[k]))
    print("AVIF is smaller than v3sc on %d of %d. Check 1: %s" % (
        sum(r["bytes"] < r["v3sc_bytes"] for r in rows.values()), len(rows), "matches" if match else "DOES NOT MATCH"))
    os.makedirs(os.path.dirname(NOTE_OUT), exist_ok=True)
    json.dump({"match": match, "total_mib": total, "note_mib": NOTE_MIB, "rows": rows}, open(NOTE_OUT, "w", newline="\n"), indent=1)


# ---- checks 2, 4 to 6, and the v3c file with level 0 alone -------------------------------------------------------------
def level0_only(folder):
    """Level 0 of a v3c file with every table row outside the first grid of each layer, and the far decoder, set to noise.
    It must not change. Level 2 must change, or the noise did not reach anything. Returns the bytes that level 0 reads."""
    import torch
    from v2_shader_bench import load
    model = load(folder)
    before, small = model.decode_level(0), model.decode_level(2)
    torch.manual_seed(0)
    bits = 0
    with torch.no_grad():
        for layer, table, parts in zip(model.layers, model.tables, model.segments):
            first, end, depth = parts[0]
            assert first == 0, "the first grid is not the first part of the table"
            bits += (end - first) * layer["ch"] * depth
            table[end:] = torch.rand_like(table[end:])
        assert model.mlp_far is not None
        for p in model.mlp_far.parameters():
            p.copy_(torch.randn_like(p))
    assert np.array_equal(model.decode_level(0), before), "%s: level 0 reads more than the first grids and the near decoder" % folder
    assert not np.array_equal(model.decode_level(2), small), "%s: the noise changed nothing, so the test says nothing" % folder
    extra = os.path.join(folder, "range.bin")                          # read by every level, if a file has it
    return (bits + 7) // 8 + os.path.getsize(os.path.join(folder, "weights.bin")) + (os.path.getsize(extra) if os.path.exists(extra) else 0)


def v3c_score(material, scene, ours):
    """Check 6: the FLIP score of the v3c decode is the one that P39 recorded."""
    assert p39.SET == "dev", "set SET=dev or leave it out: P42 uses the development materials"
    head = lines(p39.out_path(material))[0]
    errors = scene.errors(ours)
    score = sum(errors) / len(errors)
    assert abs(score - head["score"]) <= 1e-6, "%s: FLIP %.8f, P39 has %.8f" % (material, score, head["score"])
    return score, errors, head["score"]


def check_one(material):
    """Checks 2 and 6 and the level-0 test for one material. In a worker process: it writes nothing."""
    import torch
    torch.set_num_threads(2)                                           # eight workers at the same time
    ref = reference(material)
    ours, level0 = v3c_maps(material)
    score, _, was = v3c_score(material, p39.Scene(ref), ours)
    size = level0_only(v3c_folder(material))
    assert size == LEVEL0_ONLY, "%s: level 0 reads %d bytes, the rule has %d" % (material, size, LEVEL0_ONLY)
    rec, sc = v3c_record(material), sc_record(material)
    return {"record": rec["run_id"], "level0": level0, "record_level0": rec["mips"][0]["psnr_all"], "sse": sse_of(ref, ours),
            "flip": score, "flip_p39": was, "level0_only_bytes": size, "level0_unchanged": True, "v3c_bytes": v3c_bytes(material),
            "v3sc_record": sc["run_id"], "v3sc_sse": sse_of_psnr(sc["mips"][0]["psnr_all"], ref.size), "folder_sha": folder_sha(material)}


def check():
    from concurrent.futures import ProcessPoolExecutor
    if os.path.exists(CHECKS):                                         # a check that fails must not leave an old pass
        os.remove(CHECKS)
    os.environ["OMP_NUM_THREADS"] = "2"
    with ProcessPoolExecutor(len(SC)) as pool:
        rows = dict(zip(SC, pool.map(check_one, SC)))
    path = os.path.join(CACHE, "targets.json")
    kept = json.load(open(path)) if os.path.exists(path) else {}
    for material, r in rows.items():
        now = {"run_id": r["record"], "folder_sha": r["folder_sha"], "sse": r["sse"]}
        old = kept.get(material, {})
        assert old.get("folder_sha") != r["folder_sha"] or old["sse"] == r["sse"], "%s: the decode is not the one of before" % material
        kept[material] = now
        print("%-18s %s  level 0 %.6f dB (record %.6f, SSE %d)  FLIP %.7f (P39 %.7f)  level 0 alone %d B, unchanged  v3c %d B  v3sc %s SSE %d" % (
            material, r["record"], r["level0"], r["record_level0"], r["sse"], r["flip"], r["flip_p39"], r["level0_only_bytes"],
            r["v3c_bytes"], r["v3sc_record"], r["v3sc_sse"]))
    write_json(path, kept)
    write_json(CHECKS, {"passed": True, "materials": rows})
    print("checks 2 and 6 and the level-0 test passed on %d files; wrote %s" % (len(SC), CHECKS))


def checks_faults():
    if not os.path.exists(CHECKS):
        return ["%s is not there: run `check`" % CHECKS]
    done = json.load(open(CHECKS))
    if done.get("passed") is not True:
        return ["%s does not say that the checks passed" % CHECKS]
    return ["%s: the v3c folder is not the one that `check` passed" % m for m in SC
            if done["materials"].get(m, {}).get("folder_sha") != folder_sha(m)]


def chosen_maps(choice, ref):
    out = np.zeros(ref.shape, np.uint8)
    for s, record in choice.items():
        out[..., CHANNEL[s]] = decode_file(record["file"])
    if "nx" in choice:                                                 # the three-plane normal brings its own Z
        out[..., 5] = rebuild_z(out[..., 3], out[..., 4])
    return out


def check_files(material, result, ref, target_sse):
    """Check 5 on one mix. Returns the 8 maps and, for each three-plane stream, what Pillow gives against our decode: the
    largest step, and the PSNR that the stream loses with it. The rule bounds the steps of the gray streams only."""
    from PIL import Image
    choice = result["choice"]
    maps = chosen_maps(choice, ref)
    exact = sse_of(ref, maps)
    assert exact == result["sse"], "%s: the files give an error of %d, the search %d" % (material, exact, result["sse"])
    assert exact <= target_sse, "%s: the error %d is above the target %d" % (material, exact, target_sse)
    got = metrics.psnr(ref, maps)
    want = psnr_of(result["sse"], ref.size)
    assert abs(got - want) <= 1e-4, "%s: the files give %.6f dB, the search %.6f dB" % (material, got, want)
    size = sum(os.path.getsize(r["file"]) for r in choice.values())
    assert size == result["bytes"], "%s: the files have %d bytes, the search %d" % (material, size, result["bytes"])
    steps = {}
    for s, record in choice.items():
        with Image.open(record["file"]) as image:
            other = np.asarray(image.convert("RGB" if s in THREE_PLANES else "L"), np.int16)
        step = int(np.abs(other - maps[..., CHANNEL[s]].astype(np.int16)).max())
        if s in THREE_PLANES:
            source = ref[..., CHANNEL[s]]
            loss = metrics.psnr(source, maps[..., CHANNEL[s]]) - metrics.psnr(source, other.astype(np.uint8))
            steps[s] = {"step": step, "psnr_loss": loss}
        else:
            assert step <= 1, "%s %s: Pillow is %d steps from our decode" % (material, s, step)
    return maps, steps


# ---- the report --------------------------------------------------------------------------------------------------------
def word(ratios):
    if med(ratios) >= 1.2 and sum(r > 1 for r in ratios) >= 6:
        return "HOLDS"
    return "LOST" if med(ratios) <= 1.0 else "TIE"


def figures(rows, ours):
    """The numbers of one set of rows: rows[m] = (AVIF bytes, our bytes)."""
    ratios = [a / b for a, b in rows.values()]
    return {"median": med(ratios), "mean": mean(ratios), "above": sum(r > 1 for r in ratios), "n": len(ratios),
            "summed": sum(a for a, _ in rows.values()) / sum(b for _, b in rows.values()),
            "avif_mib": sum(a for a, _ in rows.values()) / MIB, ours + "_mib": sum(b for _, b in rows.values()) / MIB}


def setting(r):
    matrix = "gray" if r["matrix"] is None else "matrix %s" % r["matrix"]
    return "q%d, %d bit, %s, %s, speed %s%s, %d B" % (r["quality"], r["depth"], matrix, r["tune"], r["speed"],
                                                      "".join(", " + e for e in r.get("extra", ())), r["bytes"])


def numbers_of(solved, depths, level0):
    """The word and every number that comes from the choices. The report writes it, the replay must get the same."""
    rows = {m: {"v3c": v3c, "v3sc": v3sc, "v3c_by_depth": depths[m], "level0_only_bytes": level0[m]} for m, (v3c, v3sc) in solved.items()}
    return {"word": word([r["v3c"]["ratio"] for r in rows.values()]),
            "v3c": figures({m: (r["v3c"]["bytes"], r["v3c"]["target_bytes"]) for m, r in rows.items()}, "v3c"),
            "v3sc": figures({m: (r["v3sc"]["bytes"], r["v3sc"]["target_bytes"]) for m, r in rows.items()}, "v3sc"),
            "v3c_level0_only": figures({m: (r["v3c"]["bytes"], level0[m]) for m, r in rows.items()}, "v3c_level0"),
            "rows": rows}


def replay():
    for path in (RUNS, ROUNDS, REPLAY, OUT):
        assert os.path.exists(path), "%s is not there" % path
    kept, report = json.load(open(REPLAY)), json.load(open(OUT))
    records = lines(RUNS)
    stop_if(rounds_faults() or record_faults(records, required_jobs()))
    size = kept["resolution"]
    by_id = {r["run_id"]: r for r in records}
    solved, depths = {}, {}
    for material in SC:
        options = options_from(records, material, size)
        pairs = {(x, y): z for x, y, z in kept["pairs"][material]}
        assert all(x in by_id and y in by_id for x, y in pairs), "%s: a pair of the replay file has no record" % material

        def table_of(some, pairs=pairs, material=material):
            def z_of(i, j):
                key = some["nx"][i]["run_id"], some["ny"][j]["run_id"]
                if key not in pairs:
                    raise SystemExit("REPLAY FAILS: %s: the search asks for the pair %s, which is not in %s" % (material, key, REPLAY))
                return pairs[key]
            return z_of
        wanted = [(t["target"], t["sse"], t["record"], t["bytes"]) for t in kept["targets"][material]]
        solved[material] = results_of(material, options, table_of(options), wanted, size * size * 8)
        depths[material] = depth_bytes(options, table_of, wanted[0][1])
    again = json.loads(json.dumps(numbers_of(solved, depths, kept["level0_bytes"])))
    wrong = []

    def compare(a, b, where):
        if isinstance(a, dict) and isinstance(b, dict) and set(a) <= set(b):
            for k in a:
                compare(a[k], b[k], where + "." + str(k))
        elif a != b:
            wrong.append("%s: replay %s, report %s" % (where, str(a)[:80], str(b)[:80]))
    compare(again, report, "report")                                   # the report has more (FLIP, check 1) than the replay
    if wrong:
        print("REPLAY FAILS:\n  " + "\n  ".join(wrong[:20]))
        sys.exit(1)
    print("replay: the word %s, %d materials, every choice, byte count and ratio is the one of %s" % (again["word"], len(solved), OUT))


def cell(mix, stream):
    return setting(mix["choice"][stream]) if stream in mix["choice"] else "-"


def count(v):
    return "none" if v is None else "%d" % v


def report():
    if not os.path.exists(NOTE_OUT):
        raise SystemExit("run `note` first: check 1 comes before the run")
    noted = json.load(open(NOTE_OUT))
    explained = os.environ.get("NOTE_EXPLAINED", "").strip()
    assert "\n" not in explained, "NOTE_EXPLAINED is one line"
    if not noted["match"] and not explained:
        raise SystemExit("check 1 does not match (%s): the run stops until the cause is known. Then: NOTE_EXPLAINED=\"the cause\"" % NOTE_OUT)
    stop_if(checks_faults())
    stop_if(run_faults())
    solved, pairs, lossless, none = {}, {}, {}, []
    for material in SC:
        lossless[material] = check_lossless(material)
        pairs[material] = pairs_of(material, reference(material))
        solved[material] = solve(material, pair=pairs[material])
        none += ["%s %s: no mix reaches the target" % (material, r["target"]) for r in solved[material] if r["choice"] is None]
    stop_if(none)
    stop_if(near_faults(solved))
    extra, depths, level0s = {}, {}, {}
    for material, (v3c, v3sc) in solved.items():
        ref = reference(material)
        size = ref.shape[0]
        steps, maps = {}, {}
        for result in (v3c, v3sc):
            for layout, mix in result["layouts"].items():              # the bytes of both layouts are in the report
                if mix:
                    got, step = check_files(material, mix, ref, result["target_sse"])
                    if layout == result["layout"]:
                        maps[result["target"]], steps[result["target"]] = got, step
        ours, level0 = v3c_maps(material)
        exact = sse_of(ref, ours)
        assert exact == v3c["target_sse"], "%s: the decode has an error of %d, the search used %d" % (material, exact, v3c["target_sse"])
        scene = p39.Scene(ref)
        score, v3c_cases, _ = v3c_score(material, scene, ours)
        cases = scene.errors(maps["v3c"])
        rival = p39.result(material)
        first = rival["first"]
        options = options_of(material, size)
        depths[material] = depth_bytes(options, pairs[material].table, v3c["target_sse"])
        pairs[material].save()
        level0s[material] = level0_bytes(material)
        extra[material] = {"v3c_level0": level0, "pillow": steps, "lossless_records": lossless[material],
                           "flip": {"avif": sum(cases) / len(cases), "avif_cases": cases, "v3c": score, "v3c_cases": v3c_cases,
                                    "basis": sum(first["errors"]) / len(first["errors"]) if first else None,
                                    "basis_bytes": first["down"] * size * size / 8 if first else None,
                                    "basis_ratio": rival["figure"], "basis_match": rival["match"]},
                           "basis_by_psnr": basis_of(material, v3c_record(material))}
    numbers = numbers_of(solved, depths, level0s)
    primary, second, alone, the_word = (numbers[k] for k in ("v3c", "v3sc", "v3c_level0_only", "word"))
    rows = {m: dict(numbers["rows"][m], **extra[m]) for m in SC}
    gain = {m: (r["v3sc"]["bytes"], noted["rows"][m]["bytes"]) for m, r in rows.items()}
    write_json(REPLAY, {"resolution": reference(next(iter(SC))).shape[0], "level0_bytes": level0s,
                        "targets": {m: [{"target": r["target"], "sse": r["target_sse"], "record": r["record"], "bytes": r["target_bytes"]}
                                        for r in v] for m, v in solved.items()},
                        "pairs": {m: [[x, y, z] for (x, y), z in sorted(p.used.items())] for m, p in pairs.items()}}, indent=None)
    write_json(OUT, dict(numbers, rows=rows, note_check_match=noted["match"], note_explained=explained or None,
                         strong_over_note_bytes=sum(a for a, _ in gain.values()) / sum(b for _, b in gain.values())))

    name = p39.name
    out = ["# P42: AVIF of level 0 against the v3c file, eight development materials, seed 0", "",
           "The word of the rule: **%s**. Median ratio %.3f, above 1 on %d of %d." % (the_word, primary["median"], primary["above"], primary["n"]), "",
           "Bytes, v3c: every file of its folder, as its reader needs them (latents.bin, weights.bin, weights_far.bin, header.json). "
           "Bytes, AVIF: the whole .avif files of the streams, containers included. v3sc: the bytes of its records, its header not "
           "counted (about 0.05%), because six of its eight folders are not on this Mac.", "",
           "The search is exact over the encodes that were made: all 64 quality steps at speed 3 with tune psnr for each matrix and "
           "depth, and the other speeds and options within 3 steps of a chosen step. It is not a proof over every AVIF setting; a "
           "missed setting can only make AVIF smaller.", "",
           "The AVIF decode uses this repo's floating point color conversion. A stock decoder can lose quality on 10-bit BT.709 "
           "color (Pillow: up to 3 steps), so this favors AVIF.", "",
           "Ratio = the smallest AVIF download with the same or better level-0 PSNR (8 channels) / the download of our file. "
           "Above 1: our file is smaller. AVIF stores level 0 only. The normal is two gray images with Z rebuilt (layout xy) or "
           "one three-plane image (layout normal). The rule: `experiments/p42_avif.py`."]
    for key, ours, f in (("v3c", "v3c", primary), ("v3sc", "v3sc", second)):
        out += ["", "## Against %s%s" % (ours, "" if key == "v3c" else " (does not change the word)"), "",
                "| material | %s: level 0, record | %s bytes | AVIF bytes | AVIF level 0 | ratio | layout | color | normal X | normal Y | normal, 3 planes "
                "| roughness | AO |" % (ours, ours),
                "|" + "---|" * 13]
        for m, r in rows.items():
            x = r[key]
            out.append("| %s | %.4f dB, %s | %d | %d | %.4f dB | %.3f | %s | %s |" % (
                name(m), x["target_psnr"], x["record"], x["target_bytes"], x["bytes"], x["psnr"], x["ratio"], x["layout"],
                " | ".join(cell(x, s) for s in STREAMS)))
        out += ["", "Median %.3f, mean %.3f, above 1 on %d of %d, ratio of the summed bytes %.3f. Total: AVIF %.2f MiB, %s %.2f MiB." % (
            f["median"], f["mean"], f["above"], f["n"], f["summed"], f["avif_mib"], ours, f[ours + "_mib"])]
    out += ["", "## Each layout of the normal, and each bit depth alone (bytes of the best mix)", "",
            "| material | v3c target: xy | normal | 8-bit files only | 10-bit files only | v3sc target: xy | normal |", "|" + "---|" * 7]
    for m, r in rows.items():
        of = lambda key: [count(r[key]["layouts"][k] and r[key]["layouts"][k]["bytes"]) for k in LAYOUTS]  # noqa: E731
        out.append("| %s | %s |" % (name(m), " | ".join(of("v3c") + [count(r["v3c_by_depth"][d]) for d in ("8", "10")] + of("v3sc"))))
    out += ["", "## Pillow on the chosen color stream (PSNR of color that is lost against our decode; largest step)", "",
            "| material | v3c target | v3sc target |", "|---|---|---|"]
    for m, r in rows.items():
        out.append("| %s | %s |" % (name(m), " | ".join("%.3f dB, %d" % (r["pillow"][t]["color"]["psnr_loss"], r["pillow"][t]["color"]["step"])
                                                         for t in ("v3c", "v3sc"))))
    out += ["", "## If v3c stores level 0 only (%d bytes of parts and the header of the folder: not a file that exists)" % LEVEL0_ONLY, "",
            "| material | bytes | ratio |", "|---|---|---|"] + ["| %s | %d | %.3f |" % (
                name(m), r["level0_only_bytes"], r["v3c"]["bytes"] / r["level0_only_bytes"]) for m, r in rows.items()]
    out += ["", "Median %.3f, mean %.3f, above 1 on %d of %d, ratio of the summed bytes %.3f." % (
        alone["median"], alone["mean"], alone["above"], alone["n"], alone["summed"])]
    check1 = "it matches" if noted["match"] else "it does not match (`%s`). The cause: %s" % (NOTE_OUT, explained)
    out += ["", "## The strong setup against the setup of the note (both at the PSNR of v3sc)", "",
            "Check 1 (the note made again): %s." % check1, "",
            "| material | note setup, bytes | strong setup, bytes | strong / note |", "|---|---|---|---|"]
    out += ["| %s | %d | %d | %.3f |" % (name(m), b, a, a / b) for m, (a, b) in gain.items()]
    out += ["", "Summed: %.3f." % (sum(a for a, _ in gain.values()) / sum(b for _, b in gain.values())),
            "", "## FLIP with the picture of P39 (lower is better; the AVIF mix was chosen by PSNR, not by FLIP)", "",
            "| material | score: AVIF | v3c | Basis rival of P39 | AVIF cases 1 to 5 | v3c cases 1 to 5 | Basis download / v3c, same FLIP | Basis download / v3c, same PSNR |",
            "|" + "---|" * 8]
    five = lambda v: " ".join("%.4f" % x for x in v)  # noqa: E731
    for m, r in rows.items():
        f, b = r["flip"], r["basis_by_psnr"]
        out.append("| %s | %.5f | %.5f | %s | %s | %s | %s%.2f | %s%.2f |" % (
            name(m), f["avif"], f["v3c"], "no match" if f["basis"] is None else "%.5f" % f["basis"], five(f["avif_cases"]), five(f["v3c_cases"]),
            "" if f["basis_match"] else ">", f["basis_ratio"], ">" if b["bound"] else "", b["ratio"]))
    out += ["", "AVIF has the lower score than v3c on %d of %d." % (sum(r["flip"]["avif"] < r["flip"]["v3c"] for r in rows.values()), len(rows)),
            "The Basis downloads are whole mip chains; the AVIF download is level 0 only. Both Basis columns are against the counted "
            "bytes of the v3c record, without its header.",
            "", "## What this test does not say", "",
            "- A GPU cannot sample an AVIF file. The device must unpack it, to plain 8-bit textures or with one more lossy encode.",
            "- No result here is a result about GPU memory, load time or decode cost. It is the size of the download alone.",
            "- AVIF stores level 0 only and the device makes the mip levels; the v3c file pays for 12 levels. This favors AVIF.",
            "- Development materials and one seed. They favor codec A.",
            "- Quality is PSNR, which is not a perceptual measure.",
            "- JPEG XL, WebP and a general compressor on top of a v3c file are not tested."]
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    open(TABLE, "w", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("\nwrote %s, %s and %s" % (OUT, TABLE, REPLAY))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"note": note, "report": report, "check": check, "replay": replay}
    if what not in actions:
        raise SystemExit(__doc__)
    actions[what]()
