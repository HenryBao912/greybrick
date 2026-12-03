"""Measure NVIDIA's RTXNTC SDK on the eight materials of this repo, scored with this repo's own metrics.

Needs a PC with an NVIDIA GPU: ntc-cli compresses with CUDA. Nothing here trains codec A, so PyTorch is not
needed on that PC: only numpy and pillow.

What one run does, for one material at one bitrate:
  1. Builds the reference mip chain exactly as ntc.mips.build_mips does (2x2 box average on the stored values,
     normals scaled back to length 1, every level rounded to 8 bits) and writes all 12 levels as PNG files with
     a manifest. RTXNTC therefore compresses the same level images that ASTC and codec A were given.
  2. ntc-cli compresses the 8 channels (color 3, normal 3, roughness 1, AO 1) into one .ntc file.
  3. ntc-cli decodes that file back to PNG files, every mip level.
  4. The decoded levels 0 to 5 are scored against the reference chain with ntc.metrics.evaluate: all-channel
     PSNR, PSNR per map, normal angle. This is the function that scores ASTC and codec A.
  5. One line is appended to results/rtxntc_runs.jsonl (ids n0001, n0002, ...), and the full output of the tool
     goes to results/logs/rtxntc_<name>.log.

Chain bpp = bits of the .ntc data chunk (latents and network weights) / texels of level 0. This is the rule of
the headline table. The JSON descriptor at the start of the file is not counted, as header.json is not counted
for codec A; the record also holds the whole file size. ntc-cli prints its own "bits per pixel", but it divides
by the texels of ALL levels, so its number is about 3/4 of ours and is kept only as a cross-check.

On the PC, once:
  - Install: Visual Studio 2022 (C++ build tools), the Windows SDK, CMake, the CUDA SDK. The RTXNTC README names
    the versions it was tested with (Windows SDK 10.0.26100.0, CMake 3.31, CUDA 13.3) and the GPU driver it needs.
  - Build the SDK, from the "x64 Native Tools Command Prompt for VS 2022":
        git clone --recursive https://github.com/NVIDIA-RTX/RTXNTC.git
        cd RTXNTC && mkdir build && cd build && cmake .. && cmake --build . --config Release
    The tool is then RTXNTC/bin/windows-x64/ntc-cli.exe.
  - In this repo:
        python -m venv .venv
        .venv\\Scripts\\pip install numpy pillow
        .venv\\Scripts\\python scripts/fetch_assets.py materials
Then:
        .venv\\Scripts\\python scripts/rtxntc_compare.py --selftest
        .venv\\Scripts\\python scripts/rtxntc_compare.py --tool C:/path/to/RTXNTC/bin/windows-x64/ntc-cli.exe --dry-run
        .venv\\Scripts\\python scripts/rtxntc_compare.py --tool C:/path/to/RTXNTC/bin/windows-x64/ntc-cli.exe
        .venv\\Scripts\\python scripts/rtxntc_report.py
A run that is already in results/rtxntc_runs.jsonl is skipped, so the command can be started again after a stop.

Settings, and why:
  --bpp          ntc-cli picks a latent shape for a requested rate (--bitsPerPixel). The library knows 9 shapes;
                 the default list here is six of the rates its own study script uses (support/tools/
                 compression_study.py). The rate is counted per texel of level 0 without mips, so the chain bpp
                 that is recorded is higher. The 3.75 shape should land nearest codec A's 4.57 chain bpp; the
                 report interpolates between the measured points.
  --steps        100,000, the library default (CompressionSettings::trainingSteps). Raise it to give RTXNTC more.
  --seeds        --randomSeed, nonzero as the tool advises for stable results.
  --gdeflate none  GDeflate shrinks the file on disk, not what the GPU holds. Off, so the size is memory.
  decode         Two decodes are tried. "--vk ... --no-dithering" is the graphics path with plain rounding to
                 8 bits. The CUDA path always dithers its 8-bit output, which costs a little PSNR (about 0.2 dB at
                 45 dB, less below). The record keeps both; the report uses the one without dithering when it ran.
  color          The manifest marks color as sRGB. ntc-cli then keeps the stored sRGB values as they are, which
                 is the space PSNR is measured in here.

What cannot be made equal: RTXNTC shares latents between mip levels in its own way and samples levels during
training in its own way; its training length is its default, not tuned per material; the normal map is given
as 3 channels, as to codec A.

Other modes:
  --selftest             checks that need no GPU: the mip chain copy, the PNG round trip, the file layout, the size count
  --score FOLDER --material NAME   score an existing folder of decoded images (color.png, normal.png,
                                   roughness.png, ao.png, and mips/<map>.01.png ...) and print the rows
  --generate-mips        let ntc-cli make levels 1 and above from level 0 with its own filter. The levels are still
                         scored against our reference chain, so this is a harder test for it. Off by default.
  --int8                 score each .ntc file two times through the same Vulkan path: with CoopVec (the tool prints
                         "CoopVec [Y]" and decodes with the FP8 network weights of the file) and with --no-coopVec
                         ("CoopVec [N]", the INT8 weights). A .ntc file holds both sets of weights. The records go to
                         results/rtxntc_int8_runs.jsonl (ids i0001, ...), not to results/rtxntc_runs.jsonl, and the
                         logs to results/logs/<name>_int8.log. The top-level numbers of a record are the FP8 score, in
                         the form of the other file; the INT8 score is under "int8". Work folder: out/rtxntc_int8.
"""
import argparse
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import metrics  # noqa: E402
from ntc.data import SLICES, load_material, renormalize_u8  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "results", "rtxntc_runs.jsonl")
LOG_INT8 = os.path.join(ROOT, "results", "rtxntc_int8_runs.jsonl")
LOG_DIR = os.path.join(ROOT, "results", "logs")
MATERIALS = ["hutong_wall", "acg_tiles101", "acg_ground054", "acg_woodfloor051", "acg_fabric061", "acg_rock035",
             "acg_bark012", "standin_bricks"]
DEFAULT_BPP = [1.67, 2.5, 3.75, 5.0, 6.67, 10.0]
REPORT_LEVELS = 6  # levels 0..5 go into the tables, as in ntc/mip_run.py
# Texture name in the .ntc file, channels, swizzle. The order sets the channel order: 0-2, 3-5, 6, 7.
MAPS = [("color", "RGB"), ("normal", "RGB"), ("roughness", "R"), ("ao", "R")]


def build_mips(ref_u8):
    """Copy of ntc.mips.build_mips, which lives in a module that imports PyTorch. --selftest compares the two."""
    mips = [ref_u8]
    while mips[-1].shape[0] > 1:
        a = mips[-1].astype(np.float64)
        a = 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])
        a = metrics.to_u8(a / 255.0)
        a[..., SLICES["normal"]] = renormalize_u8(a[..., SLICES["normal"]])
        mips.append(a)
    return mips


def reference_chain(material):
    ref, _ = load_material(os.path.join(ROOT, "textures", material, "material.json"))
    assert ref.shape[0] == ref.shape[1] and ref.shape[0] & (ref.shape[0] - 1) == 0, "square power of two expected"
    return build_mips(ref)


def save_map(level_u8, name, path):
    a = level_u8[..., SLICES[name]]
    Image.fromarray(a if a.shape[-1] == 3 else a[..., 0]).save(path)


def write_inputs(mips, folder, generate_mips=False):
    """The reference chain as PNG files plus the manifest that hands each file to its texture and mip level."""
    os.makedirs(folder, exist_ok=True)
    entries = []
    for k, level in enumerate(mips[:1] if generate_mips else mips):
        for name, swizzle in MAPS:
            file_name = "%s_%02d.png" % (name, k)
            save_map(level, name, os.path.join(folder, file_name))
            entry = {"fileName": file_name, "name": name, "channelSwizzle": swizzle, "isSRGB": name == "color"}
            if k > 0:
                entry["mipLevel"] = k
            entries.append(entry)
    manifest = os.path.join(folder, "manifest.json")
    with open(manifest, "w") as f:
        json.dump({"textures": entries}, f, indent=1)
    return manifest


def find_level_file(folder, name, k):
    """ntc-cli writes <name>.png for level 0 and mips/<name>.<NN>.png for the others."""
    if k == 0:
        candidates = [os.path.join(folder, name + ".png")]
    else:
        candidates = [os.path.join(folder, "mips", "%s.%02d.png" % (name, k)), os.path.join(folder, "mips", "%s.%d.png" % (name, k)),
                      os.path.join(folder, "%s.%02d.png" % (name, k))]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def load_decoded(folder, n_levels):
    """Decoded levels as uint8 (size, size, 8), for as many levels as have all four maps on disk."""
    levels = []
    for k in range(n_levels):
        parts = []
        for name, swizzle in MAPS:
            path = find_level_file(folder, name, k)
            if path is None:
                return levels
            # A one-channel map is read from the red channel. The Vulkan path of ntc-cli saves it as a palette PNG
            # with the colours (value, 0, 0), which a conversion to "L" would scale by 0.299. The CUDA path saves
            # a grayscale PNG, where red equals the value.
            a = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            parts.append(a[..., :len(swizzle)])
        levels.append(np.concatenate(parts, axis=-1))
    return levels


def level_rows(mips, decoded):
    """Per-level metrics for the levels that go into the tables. Same form as ntc.mip_run.level_rows."""
    return [{"level": k, "size": mips[k].shape[0], **metrics.evaluate(mips[k], decoded[k])}
            for k in range(min(REPORT_LEVELS, len(mips), len(decoded)))]


def container_sizes(path):
    """Sizes inside a .ntc file (docs/TextureSetFile.md): signature NTEX, version, then offset and size of the
    JSON chunk and of the data chunk, 8 bytes each, little-endian."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(40)
    if len(head) < 40 or head[:4] != b"NTEX":
        return {"file_bytes": size, "json_bytes": None, "data_bytes": None}
    _, json_size, _, data_size = struct.unpack("<QQQQ", head[8:40])
    return {"file_bytes": size, "json_bytes": json_size, "data_bytes": data_size}


def run_tool(command, log_lines):
    t0 = time.time()
    r = subprocess.run(command, capture_output=True, text=True, errors="replace")
    seconds = time.time() - t0
    out = (r.stdout or "").replace("\r", "\n")
    log_lines += ["> " + " ".join(command), "exit code %d, %.1f s" % (r.returncode, seconds), out, r.stderr or "", ""]
    return r.returncode, out, seconds


def find(pattern, text, cast=str, last=False):
    hits = re.findall(pattern, text)
    if not hits:
        return None
    return cast(hits[-1] if last else hits[0])


def parse_report(out):
    """What ntc-cli printed about its own run. Kept as a cross-check, not used for any score."""
    return {
        "gpu": find(r"Using (.+?) with CUDA API", out) or find(r"Using (.+?) with .+ API\.", out),
        "latent_shape": find(r"(gridSizeScale \d+ --numFeatures \d+)", out),
        "base_bpp": find(r"Base compression rate: --bitsPerPixel ([0-9.]+)", out, float),
        "overall_psnr": {kind: float(v) for kind, v in re.findall(r"Overall PSNR \((\w+) weights\): ([0-9.]+|inf) dB", out)},
        "mip_psnr": [float(v) for v in re.findall(r"MIP\s+\d+\s+PSNR: ([0-9.]+|inf) dB", out)],
        "file_line": find(r"((?:Estimated file|File) size: \d+ bytes, [0-9.]+ bits per pixel)", out, last=True),
        "ms_per_step": find(r"Training: \d+ steps, ([0-9.]+) ms/step", out, float, last=True),
    }


def commands_for(tool, manifest, ntc_file, folder, bpp, seed, steps, generate_mips):
    compress = [tool, "--loadManifest", manifest, "--compress", "--bitsPerPixel", "%g" % bpp, "--trainingSteps", str(steps),
                "--randomSeed", str(seed), "--gdeflate", "none", "--decompress", "--saveCompressed", ntc_file]
    if generate_mips:
        compress.insert(3, "--generateMips")
    save = ["--saveImages", None, "--saveMips", "--imageFormat", "png", "--bcFormat", "none"]
    vk = [tool, "--vk", "--loadCompressed", ntc_file] + save + ["--no-dithering"]
    cuda = [tool, "--loadCompressed", ntc_file, "--decompress"] + save
    vk_int8 = vk + ["--no-coopVec"]  # without CoopVec the Vulkan path decodes with the INT8 weights
    vk[vk.index(None)] = folder + "_vk"
    vk_int8[vk_int8.index(None)] = folder + "_vk_int8"
    cuda[cuda.index(None)] = folder + "_cuda"
    return compress, vk, cuda, vk_int8


def next_id(log=LOG):
    count = sum(1 for _ in open(log)) if os.path.exists(log) else 0
    return ("i%04d" if log == LOG_INT8 else "n%04d") % (count + 1)


def done_names(log=LOG):
    if not os.path.exists(log):
        return set()
    return {json.loads(line)["name"] for line in open(log) if line.strip()}


def run_name(args, material, bpp, seed):
    return "rtxntc_%s_b%g_seed%d%s%s" % (material, bpp, seed, "" if args.steps == 100000 else "_s%dk" % (args.steps // 1000),
                                         "_genmips" if args.generate_mips else "")


def one_run(args, material, mips, manifest, bpp, seed, version):
    size = mips[0].shape[0]
    name = run_name(args, material, bpp, seed)
    work = os.path.join(args.work, material)
    ntc_file = os.path.join(work, name + ".ntc")
    compress, vk, cuda, vk_int8 = commands_for(args.tool, manifest, ntc_file, os.path.join(work, name), bpp, seed, args.steps,
                                               args.generate_mips)
    decodes = (("vk", vk), ("cuda", cuda)) + ((("vk_int8", vk_int8),) if args.int8 else ())
    log = LOG_INT8 if args.int8 else LOG
    if args.dry_run:
        for c in (compress,) + tuple(c for _, c in decodes):
            print(" ".join(c))
        return
    log_lines = []
    code, out, seconds = run_tool(compress, log_lines)
    rows, decode_seconds, coopvec = {}, {}, {}
    if code == 0 and os.path.exists(ntc_file):
        for kind, command in decodes:
            folder = command[command.index("--saveImages") + 1]
            shutil.rmtree(folder, ignore_errors=True)
            c2, out2, s2 = run_tool(command, log_lines)
            coopvec[kind] = find(r"CoopVec \[(\w)\]", out2)
            decoded = load_decoded(folder, len(mips)) if c2 == 0 else []
            if len(decoded) >= min(REPORT_LEVELS, len(mips)) and all(d.shape == m.shape for d, m in zip(decoded, mips)):
                rows[kind] = level_rows(mips, decoded)
                decode_seconds[kind] = round(s2, 1)
            if not args.keep_images:
                shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_name = name + ("_int8" if args.int8 else "")
    with open(os.path.join(LOG_DIR, log_name + ".log"), "w") as f:
        f.write("\n".join(log_lines))
    if not rows:
        print("FAILED %s: see results/logs/%s.log" % (name, log_name))
        return
    if args.int8 and not ("vk" in rows and "vk_int8" in rows and coopvec.get("vk") == "Y" and coopvec.get("vk_int8") == "N"):
        # Both scores must come from the Vulkan path, one with CoopVec and one without. No record otherwise.
        print("FAILED %s: no pair of Vulkan decodes (CoopVec printed: %s): see results/logs/%s.log" % (name, coopvec, log_name))
        return
    kind = "vk" if "vk" in rows else "cuda"
    sizes = container_sizes(ntc_file)
    counted = sizes["data_bytes"] if sizes["data_bytes"] else sizes["file_bytes"]
    report = parse_report(out)
    rec = {
        "run_id": next_id(log), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "rtxntc", "name": name, "material": material,
        "resolution": size, "mip": "full chain; top-level metrics are level 0",
        "mip_source": "made by ntc-cli (--generateMips), scored against our reference chain" if args.generate_mips
                      else "our reference chain (the rule of ntc.mips.build_mips), all %d levels given to ntc-cli" % len(mips),
        "requested_bpp": bpp, "seed": seed, "training_steps": args.steps, "bits": counted * 8, "bytes": counted,
        "bpp": metrics.bpp(counted * 8, size, size),
        "bpp_counts": "the data chunk of the .ntc file" if sizes["data_bytes"] else "the whole .ntc file (header not readable)",
        **sizes, "bpp_whole_file": metrics.bpp(sizes["file_bytes"] * 8, size, size), "seconds": round(seconds, 1),
        "decode": "Vulkan, no dithering" if kind == "vk" else "CUDA, dithered 8-bit output",
        **{key: val for key, val in rows[kind][0].items() if key not in ("level", "size")}, "mips": rows[kind],
        "mips_other_decode": {k: v for k, v in rows.items() if k not in (kind, "vk_int8")}, "decode_seconds": decode_seconds,
        "tool_reported": report, "tool_version": version, "gpu": report["gpu"],
        "commands": [" ".join(c) for c in (compress, vk, cuda)],
    }
    if args.int8:
        rec["weights"] = "FP8 (the Vulkan decode with CoopVec)"
        rec["coopvec_printed"] = coopvec
        rec["int8"] = {"decode": "Vulkan, no CoopVec, no dithering", "weights": "INT8",
                       **{key: val for key, val in rows["vk_int8"][0].items() if key not in ("level", "size")}, "mips": rows["vk_int8"]}
        rec["commands"].append(" ".join(vk_int8))
    with open(log, "a", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")
    per = "  ".join("%.2f" % r["psnr_all"] for r in rec["mips"])
    print("%s %-44s chain bpp %6.3f  PSNR by level: %s  %5.0fs  (%s)" % (rec["run_id"], name, rec["bpp"], per, seconds, rec["decode"]))
    if args.int8:
        print("%s %-44s                   INT8 weights:  %s" % ("", "", "  ".join("%.2f" % r["psnr_all"] for r in rec["int8"]["mips"])))
    # A large gap to the tool's own level-0 score points at a layout error (channel order, flip), not at quality.
    own = report["mip_psnr"][0] if report["mip_psnr"] else None
    if own is not None and abs(own - rec["psnr_all"]) > 0.5:
        print("  CHECK: ntc-cli reports %.2f dB for level 0, this script measures %.2f dB" % (own, rec["psnr_all"]))
    if not args.keep_files:
        os.remove(ntc_file)


def selftest():
    material = "standin_bricks"
    mips = reference_chain(material)
    print("reference chain of %s: %d levels, %d down to %d" % (material, len(mips), mips[0].shape[0], mips[-1].shape[0]))
    try:
        from ntc.mips import build_mips as original
        same = all(np.array_equal(a, b) for a, b in zip(mips, original(mips[0])))
        print("ok   mip chain copy equals ntc.mips.build_mips" if same else "FAIL mip chain copy differs from ntc.mips.build_mips")
        assert same
    except ImportError:
        print("skip mip chain copy against ntc.mips.build_mips (PyTorch is not installed here)")
    with tempfile.TemporaryDirectory() as d:
        manifest = write_inputs(mips, os.path.join(d, "input"))
        entries = json.load(open(manifest))["textures"]
        assert len(entries) == 4 * len(mips)
        # Lay the input files out the way ntc-cli saves decoded images, and read them back as "decoded".
        out = os.path.join(d, "decoded")
        os.makedirs(os.path.join(out, "mips"))
        for e in entries:
            k = e.get("mipLevel", 0)
            dst = os.path.join(out, e["name"] + ".png") if k == 0 else os.path.join(out, "mips", "%s.%02d.png" % (e["name"], k))
            shutil.copyfile(os.path.join(d, "input", e["fileName"]), dst)
        decoded = load_decoded(out, len(mips))
        assert len(decoded) == len(mips) and all(np.array_equal(a, b) for a, b in zip(decoded, mips))
        print("ok   PNG round trip of all %d levels is exact, in the layout ntc-cli saves" % len(mips))
        rows = level_rows(mips, decoded)
        assert len(rows) == REPORT_LEVELS and all(r["psnr_all"] == float("inf") for r in rows)
        # One step of error on every value of one level must read as 20 log10(255) dB on that level only.
        off = [m.copy() for m in mips]
        off[2] = np.where(off[2] < 255, off[2] + 1, off[2] - 1).astype(np.uint8)
        rows = level_rows(mips, off)
        assert abs(rows[2]["psnr_all"] - 48.1308) < 1e-3 and rows[1]["psnr_all"] == float("inf")
        print("ok   scoring: identical levels give inf, one step of error gives %.4f dB" % rows[2]["psnr_all"])
        fake = os.path.join(d, "fake.ntc")
        with open(fake, "wb") as f:
            f.write(b"NTEX" + struct.pack("<I", 0x100) + struct.pack("<QQQQ", 40, 1000, 1040, 2393428) + b"\0" * (1000 + 2393428))
        s = container_sizes(fake)
        assert s == {"file_bytes": 40 + 1000 + 2393428, "json_bytes": 1000, "data_bytes": 2393428}
        assert abs(metrics.bpp(s["data_bytes"] * 8, 2048, 2048) - 4.5651) < 1e-4
        print("ok   size count: a data chunk of 2,393,428 bytes at 2048 is %.4f chain bpp" % metrics.bpp(s["data_bytes"] * 8, 2048, 2048))
    print("all checks passed")


def main():
    p = argparse.ArgumentParser(description="RTXNTC on the eight materials, scored as this repo scores its own files.")
    p.add_argument("--tool", default=os.environ.get("NTC_CLI"), help="path to ntc-cli (or set NTC_CLI)")
    p.add_argument("--materials", nargs="+", default=MATERIALS, help="folders in textures/")
    p.add_argument("--bpp", nargs="+", type=float, default=DEFAULT_BPP, help="rates to ask ntc-cli for (--bitsPerPixel)")
    p.add_argument("--seeds", nargs="+", type=int, default=[1])
    p.add_argument("--steps", type=int, default=100000, help="training steps (the library default is 100000)")
    p.add_argument("--work", help="folder for inputs, .ntc files and decoded images (default out/rtxntc, or out/rtxntc_int8 with --int8)")
    p.add_argument("--int8", action="store_true", help="score the FP8 and the INT8 weights of each file; records go to results/rtxntc_int8_runs.jsonl")
    p.add_argument("--generate-mips", action="store_true", help="let ntc-cli make the mip levels from level 0")
    p.add_argument("--keep-images", action="store_true", help="keep the decoded PNG files")
    p.add_argument("--keep-files", action="store_true", help="keep the .ntc files")
    p.add_argument("--dry-run", action="store_true", help="print the ntc-cli commands and stop")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--score", help="score this folder of decoded images, with --material")
    p.add_argument("--material", help="material for --score")
    args = p.parse_args()
    args.work = args.work or os.path.join(ROOT, "out", "rtxntc_int8" if args.int8 else "rtxntc")
    if args.selftest:
        return selftest()
    if args.score:
        mips = reference_chain(args.material)
        for r in level_rows(mips, load_decoded(args.score, len(mips))):
            print("level %d (%4d): all %.4f | color %.2f | normal %.2f | roughness %.2f | AO %.2f dB | normal angle %.2f deg" % (
                r["level"], r["size"], r["psnr_all"], r["psnr_color"], r["psnr_normal"], r["psnr_roughness"], r["psnr_ao"], r["normal_angle_deg"]))
        return
    if not args.tool:
        raise SystemExit("give --tool PATH_TO_NTC_CLI (or --selftest, --score)")
    version = None
    if not args.dry_run:
        code, out, _ = run_tool([args.tool, "--version"], [])
        if code != 0:
            raise SystemExit("could not run %s --version" % args.tool)
        version = " | ".join(line.strip() for line in out.splitlines() if line.strip())
        print("ntc-cli:", version)
    log = LOG_INT8 if args.int8 else LOG
    done = done_names(log)
    for material in args.materials:
        mips = reference_chain(material)
        manifest = os.path.join(args.work, material, "input", "manifest.json")
        if not args.dry_run:
            manifest = write_inputs(mips, os.path.join(args.work, material, "input"), args.generate_mips)
        for seed in args.seeds:
            for bpp in args.bpp:
                name = run_name(args, material, bpp, seed)
                if name in done:
                    print("skip", name, "(already in results/%s)" % os.path.basename(log))
                    continue
                one_run(args, material, mips, manifest, bpp, seed, version)
        if not args.dry_run and not args.keep_images:
            shutil.rmtree(os.path.join(args.work, material, "input"), ignore_errors=True)


if __name__ == "__main__":
    main()
