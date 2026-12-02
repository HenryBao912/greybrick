"""Write the data folder of the phone benchmark (phone/GreybrickBench.swiftpm/Data), and check its Mac runs.

Usage: scripts/phone_export.py export [SOURCE]       SOURCE = a folder that holds out/ (and, if it is there, runs_cache/);
                                                     default: this repo
       scripts/phone_export.py check DUMP [SOURCE]   DUMP = the folder `phone_bench DATA cache REPEATS DUMP` wrote
       scripts/phone_export.py add FILE              FILE = the JSON lines the app shared; appends them to results/runs.jsonl

export writes two parts:
  decode/   stage 1, the cost of one decode (shader/decode_bench.swift, P12.4). From the two-decoder, mip-0-only files
            out/hutong_wall_A2_4.03bpp (64,64 and 16,16) and out/hutong_wall_A2c32_4.03bpp (32,32): the latents as
            16-bit texels, the weights as 16-bit floats, and the PyTorch decode for the check. The app must stay small,
            so only every 4th row of each PyTorch decode is kept (a quarter of the values, spread over the whole image).
  cache/    stage 2, the texel cache loop (shader/cache_demo.swift, P15.4). From the chain file
            out/hutong_wall_Amip2c32_d2_4.57bpp (64,64 and 32,32): latents, weights, the ASTC chain of equal memory,
            and for the last frame of each camera move the trilinear view computed in Python from the decoded chain
            (every 8th row). The per-pixel lookups are NOT exported: the phone computes them (Core/CacheBench.swift).
ASTC files are taken from SOURCE/runs_cache when they are there; if not, astcenc encodes them again (-thorough).

check compares the last frame of each move, as the Mac run of the phone code dumped it, with the full Python view, the
way scripts/cache_demo.py checks its runs: share of values within 1 step, largest difference, PSNR of both views.

add gives every line a run id and puts it in the run record (run it from the repo root). Each line keeps the time the
phone wrote.
"""
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_plane as rp  # noqa: E402
from cache_sim import FPS, H, MOVES, N_LEVELS, SIZE, TEXELS_PER_M, TILE, W, WORLD_TILE  # noqa: E402
from ntc import container, mip_container  # noqa: E402
from ntc.astc import astc_material  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.mips import build_mips  # noqa: E402
from ntc.run import log_run  # noqa: E402
from render_plane_trilinear import trilinear  # noqa: E402

DEST = os.path.join(ROOT, "phone", "GreybrickBench.swiftpm", "Data")
DECODE_SETS = [("a2", "out/hutong_wall_A2_4.03bpp", ("big", "small")), ("a2c32", "out/hutong_wall_A2c32_4.03bpp", ("small",))]
CHAIN = "out/hutong_wall_Amip2c32_d2_4.57bpp"
BLOCKS = {"color": "10x10", "normal": "10x10", "packed": "12x12"}     # the ASTC chain of equal memory (run r0792)
DECODE_ROWS, VIEW_ROWS, REST_WIDTH = 4, 8, 256
SLOTS, BUDGET, CAPACITY = 38, 32, 628                                 # as scripts/cache_demo.py: 628 tiles = 21 MB


def astc_files(source, material, levels):
    """Paths of the ASTC chain files, {map: [one per level]}. Encoded again if SOURCE does not have them."""
    mat = load_material(material, None)[0]
    tag, size = material_tag(material), mat.shape[0]
    have = os.path.join(source, "runs_cache", "astc_chain_%s_%d" % (tag, size))
    path = lambda root, k, t: os.path.join(root, "level%d" % k, "%s_%s.astc" % (t, BLOCKS[t]))  # noqa: E731
    if all(os.path.exists(path(have, k, t)) for k in range(levels) for t in BLOCKS):
        root = have
    else:
        root = os.path.join(ROOT, "out", "phone_astc_%s_%d" % (tag, size))
        for k, m in enumerate(build_mips(mat)[:levels]):
            astc_material(m, BLOCKS, os.path.join(root, "level%d" % k))
    return {t: [path(root, k, t) for k in range(levels)] for t in BLOCKS}


def label(which, hidden):
    return "big" if which == "big" else "small%d" % hidden


def export_decode(source):
    out = os.path.join(DEST, "decode")
    os.makedirs(os.path.join(out, "astc"), exist_ok=True)
    sets, material = [], None
    for name, folder, decoders in DECODE_SETS:
        model = container.load(os.path.join(source, folder))
        os.makedirs(os.path.join(out, name), exist_ok=True)
        grid = model.grids[0].detach().numpy()                       # (G, G, channels), values k / 3
        assert grid.shape[2] == 8 and model.cfg["grids"][0]["bits"] == 2, "the shader packs 8 channels of 2 bits into 16 bits"
        codes = np.round(grid * 3).astype(np.uint16)
        sum(codes[..., k] << (2 * k) for k in range(8)).astype("<u2").tofile(os.path.join(out, name, "latents.r16"))
        entries = []
        for which in decoders:
            mlp = model.mlp if which == "big" else model.aux
            hidden = model.cfg["hidden"][0] if which == "big" else model.cfg["aux_hidden"][0]
            flat = np.concatenate([p.detach().numpy().ravel() for p in mlp.parameters()])
            flat.astype("<f2").tofile(os.path.join(out, name, which + ".f16"))     # the weights are FP16 values already: exact
            model.use_aux = which == "small"
            model.decode_image()[::DECODE_ROWS].tofile(os.path.join(out, name, "ref_%s.u8" % which))
            entries.append({"which": which, "label": label(which, hidden), "hidden": hidden, "weights": which, "reference": "ref_%s.u8" % which})
        material, size, g = model.cfg["material"], model.height, grid.shape[0]
        sets.append({"folder": name, "source_folder": folder, "decoders": entries})
    astc = []
    for t, paths in astc_files(source, material, 1).items():
        shutil.copyfile(paths[0], os.path.join(out, "astc", "%s.astc" % t))
        astc.append({"block": BLOCKS[t], "file": "astc/%s.astc" % t})
    json.dump({"size": size, "grid": g, "channels": 8, "material": material_tag(material), "rows_step": DECODE_ROWS, "sets": sets, "astc": astc},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("wrote", out)


def camera(move, f, u0, v0):
    """As scripts/cache_demo.py."""
    speed, turn = MOVES[move]
    yaw = np.radians(turn) * f / FPS
    return u0 * np.cos(yaw) - v0 * np.sin(yaw), u0 * np.sin(yaw) + v0 * np.cos(yaw) + speed * TEXELS_PER_M * f / FPS


def last_frame(move):
    """The lookup of the last frame of a move as scripts/cache_demo.py exports it: 32-bit floats."""
    rp.W, rp.H, rp.PITCH_DEG = W, H, 25.0
    u0, v0, lod, hit = rp.plane_lookup(SIZE, WORLD_TILE)
    u, v = camera(move, FPS, u0, v0)
    look = np.stack([u, v, np.where(hit, lod, 0.0), hit], axis=-1).astype("<f4").astype(np.float64)
    return look[..., 0], look[..., 1], look[..., 2], look[..., 3] > 0.5


def decoded_chains(source):
    model = mip_container.load(os.path.join(source, CHAIN))
    chains = {}
    for which in ("big", "small"):
        model.use_aux = which == "small"
        chains[which] = [model.decode_level(k) for k in range(model.n_levels)]
    return model, chains


def export_cache(source):
    out = os.path.join(DEST, "cache")
    os.makedirs(os.path.join(out, "astc"), exist_ok=True)
    model, chains = decoded_chains(source)
    assert model.size == SIZE and model.n_levels == N_LEVELS
    codes = np.round((model.table.detach() * model.row_steps).numpy()).astype(np.uint32)   # integer code of every latent
    first = int(model.gsize[0]) ** 2
    assert model.ch == 8 and model.bits == 2 and model.low_bits == 4, "the shader packs 8x2 bits and 8x4 bits"
    sum(codes[:first, k] << (2 * k) for k in range(8)).astype("<u2").tofile(os.path.join(out, "latents0.r16"))
    rest = sum(codes[first:, k] << (4 * k) for k in range(8)).astype("<u4")
    np.concatenate([rest, np.zeros(-len(rest) % REST_WIDTH, "<u4")]).tofile(os.path.join(out, "latents_rest.r32"))
    decoders = []
    for which, mlp in (("big", model.mlp), ("small", model.aux)):
        np.concatenate([p.detach().numpy().ravel() for p in mlp.parameters()]).astype("<f2").tofile(os.path.join(out, which + ".f16"))
        hidden = model.cfg["hidden"][0] if which == "big" else model.cfg["aux_hidden"][0]
        decoders.append({"which": which, "label": label(which, hidden), "hidden": hidden, "weights": which})
    for move in MOVES:
        u, v, lod, hit = last_frame(move)
        for which in chains:
            np.round(trilinear(chains[which], u, v, lod)[0]).astype(np.uint8)[::VIEW_ROWS].tofile(os.path.join(out, "py_last_%s_%s.u8" % (move, which)))
    astc = []
    for t, paths in astc_files(source, model.cfg["material"], N_LEVELS).items():
        for k, p in enumerate(paths):
            shutil.copyfile(p, os.path.join(out, "astc", "%s_%d.astc" % (t, k)))
        astc.append({"block": BLOCKS[t], "files": ["astc/%s_%d.astc" % (t, k) for k in range(N_LEVELS)]})
    meta = {"size": SIZE, "width": W, "height": H, "n_levels": N_LEVELS, "in_dim": 4 * 8 + 12 + N_LEVELS,
            "gsize": [int(g) for g in model.gsize], "goff": [0] + [int(o) - first for o in model.goff[1:]], "rest_width": REST_WIDTH,
            "material": material_tag(model.cfg["material"]), "source_folder": CHAIN, "decoders": decoders, "astc": astc,
            "tile": TILE, "slots": SLOTS, "budget": BUDGET, "capacity": CAPACITY, "rows_step": VIEW_ROWS,
            "fps": FPS, "world_tile": WORLD_TILE, "texels_per_m": TEXELS_PER_M,
            "moves": [{"name": m, "metres_per_second": s, "degrees_per_second": t} for m, (s, t) in MOVES.items()]}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print("wrote", out)


def check(dump, source):
    """The Mac run of the phone code against Python: the last frame of each move, every pixel that shows the plane."""
    model, chains = decoded_chains(source)
    ref = build_mips(load_material(model.cfg["material"], model.cfg.get("size"))[0])
    for move in MOVES:
        u, v, lod, hit = last_frame(move)
        target = trilinear(ref, u, v, lod)[0]
        for which in chains:
            py = np.round(trilinear(chains[which], u, v, lod)[0])
            shader = np.fromfile(os.path.join(dump, "shader_%s_%s_last.u8" % (which, move)), np.uint8).reshape(H, W, 8)
            diff = np.abs(shader.astype(np.int16) - py.astype(np.int16))[hit]
            print("%-5s %-5s last frame %.2f dB (Python %.2f), %.4f%% of values within 1 step, largest difference %d" % (
                move, which, rp.psnr(target, shader, hit), rp.psnr(target, py, hit), 100 * float((diff <= 1).mean()), int(diff.max())), flush=True)


def add(path):
    for line in open(path):
        if line.strip():
            rec = json.loads(line)
            print(log_run(rec), rec["name"])


if __name__ == "__main__":
    if sys.argv[1] == "add":
        add(sys.argv[2])
        sys.exit(0)
    source = sys.argv[-1] if len(sys.argv) > (3 if sys.argv[1] == "check" else 2) else ROOT
    if sys.argv[1] == "export":
        export_decode(source)
        export_cache(source)
        total = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(DEST) for f in files)
        print("data folder: %.1f MB" % (total / 1e6))
    else:
        check(sys.argv[2], source)
