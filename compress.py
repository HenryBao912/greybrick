"""Compress one material. Example:

    .venv/bin/python compress.py --material textures/hutong_wall/material.json --recipe v3c
    .venv/bin/python compress.py --material textures/hutong_wall/material.json --target-bpp 4.0 --out out/

--recipe names a frozen recipe of the clean tests (ntc/presets.py, RECIPES): v3c is the one the README recommends,
v2 the one before it. A recipe fixes the rate (v3c: 4.672 bpp for the chain at 2048x2048), so it takes no --target-bpp.

Writes out/<material>_<codec>_<bpp>/ (header.json, latents, weights.bin), then decodes FROM THOSE
FILES and prints size and quality, so the printed numbers describe what is on disk.
"""
import argparse
import os
import time

import torch

from ntc import container, filtered, metrics, presets
from ntc.codec_b import astc_latents
from ntc.data import material_tag
from ntc.run import build_and_train, log_run, summary_line
from ntc.train import train


def compress_mips(args):
    """Full mip chain (ntc/mips.py): train, write the files, decode every level from the files, log one row."""
    from ntc.data import load_material
    from ntc.mip_run import run_mip
    size = load_material(args.material, args.size)[0].shape[0]
    cfg = presets.codec_a_mips(args.target_bpp, args.decoder, size, two=args.two_decoders, cheap=args.cheap)
    two = ("2" if args.cheap == 16 else "2c%d" % args.cheap) if args.two_decoders else ""
    cfg["mip_decay"] = args.mip_decay
    name = "%s_Amip%s%s_%gbpp" % (material_tag(args.material), two, "" if args.mip_decay == 4 else "_d%g" % args.mip_decay, args.target_bpp)
    folder = os.path.join(args.out, name)
    cfg.update({"name": "cli_" + name, "material": args.material, "size": args.size, "save_folder": folder})
    if args.steps:
        cfg["steps"] = args.steps
    rec = run_mip(cfg)
    print("wrote %s: %d bytes counted (%.3f bpp for the whole chain), compression time %.0f s" % (
        folder, rec["bits"] // 8, rec["bpp"], rec["seconds"]))


def compress_recipe(args):
    """A frozen recipe (ntc/presets.py): train, write the files, decode every level from the files, log one row."""
    from ntc.mip_run import run_mip
    cfg = presets.recipe(args.recipe, cuda=torch.cuda.is_available())
    name = "%s_%s" % (material_tag(args.material), args.recipe)
    folder = os.path.join(args.out, name)
    cfg.update({"name": "cli_" + name, "material": args.material, "size": args.size, "seed": args.seed,
                "save_folder": folder})
    if args.steps:
        cfg["steps"] = args.steps
    rec = run_mip(cfg)
    print("wrote %s: %d bytes counted (%.3f bpp for the whole chain), compression time %.0f s" % (
        folder, rec["bits"] // 8, rec["bpp"], rec["seconds"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--material", required=True, help="path to a material.json")
    p.add_argument("--recipe", choices=sorted(presets.RECIPES), default=None,
                   help="a frozen recipe of the clean tests, with a full mip chain (v3c is the recommended one); "
                        "the rate is part of the recipe")
    p.add_argument("--target-bpp", type=float, default=None, help="total bits per pixel for the whole material")
    p.add_argument("--seed", type=int, default=0, help="with --recipe: the training seed (the clean tests used 0, 1, 2)")
    p.add_argument("--out", default="out/")
    p.add_argument("--codec", choices=["A", "B"], default="A")
    p.add_argument("--decoder", choices=["quality", "mobile"], default="quality")
    p.add_argument("--weights", choices=["fp32", "fp16", "int8"], default="fp32")
    p.add_argument("--size", type=int, default=None, help="downsample to size x size first (default: native)")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--mips", action="store_true", help="codec A with a full mip chain; --target-bpp then counts the whole chain")
    p.add_argument("--two-decoders", action="store_true",
                   help="codec A: also store a cheap 16,16 decoder that reads the same latents (one file, two decode costs)")
    p.add_argument("--cheap", type=int, choices=[16, 32], default=32,
                   help="with --two-decoders: hidden width of the cheap decoder (32 = 2,688 multiply-adds, 16 = 1,088). "
                        "P12.1: with 32 the cheap decoder is above ASTC on all eight materials")
    p.add_argument("--mip-decay", type=float, default=2.0,
                   help="with --mips: how fast the sampling share falls per level. 4 = every texel equally often (best level 0), "
                        "2 = far levels sampled more (P12.2: better rendered view, about 0.3 dB less on level 0)")
    args = p.parse_args()
    if args.recipe:
        if args.target_bpp is not None or args.mips or args.two_decoders or args.codec != "A":
            p.error("--recipe fixes the codec and the rate: leave out --target-bpp, --mips, --two-decoders and --codec")
        return compress_recipe(args)
    if args.target_bpp is None:
        p.error("give --recipe or --target-bpp")
    if args.two_decoders and (args.codec != "A" or args.decoder != "quality"):
        p.error("--two-decoders needs codec A with the quality decoder")
    if args.mips:
        return compress_mips(args)

    tag = material_tag(args.material)
    two = ("2" if args.cheap == 16 else "2c%d" % args.cheap) if args.two_decoders else ""
    name = "%s_%s%s_%gbpp" % (tag, args.codec, two, args.target_bpp)
    folder = os.path.join(args.out, name)
    if args.codec == "A":
        from ntc.data import load_material
        h, w, _ = load_material(args.material, args.size)[0].shape
        cfg = presets.codec_a(args.target_bpp, args.decoder, args.weights, h, w, two=args.two_decoders, cheap=args.cheap)
    else:
        cfg = presets.codec_b(args.target_bpp, args.decoder)
    cfg.update({"name": "cli_" + name, "material": args.material, "size": args.size})
    if args.steps:
        cfg["steps"] = args.steps

    t0 = time.time()
    model, ref, _, cfg = build_and_train(cfg)
    astc_files = None
    if args.codec == "B":
        work = os.path.join(folder, "work")
        astc_latents(model, "4x4", work)  # latents are now what ASTC really stores
        target = torch.from_numpy(ref.reshape(-1, 8)).to(model.grids[0].device).float() / 255.0
        train(model, target, {**cfg, "steps": 4000, "lr_mlp": 0.002})  # MLP adapts to the decoded latents
        astc_files = [os.path.join(work, "latent_g%d_t%d_4x4.astc" % (i, t))
                      for i, g in enumerate(cfg["grids"]) for t in range(g["ch"] // 4)]
    bits = container.save(model, folder, weight_mode=cfg["weight_mode"], astc_files=astc_files)
    seconds = time.time() - t0

    loaded = container.load(folder, device=str(model.grids[0].device))
    decoded = loaded.decode_image()  # from the files only
    h, w, _ = ref.shape
    rec = {"method": "ours", "codec": args.codec, "name": cfg["name"], "material": tag, "resolution": h, "mip": "0 only",
           "device": str(model.grids[0].device), "seed": cfg["seed"], "bits": bits, "bytes": bits / 8,
           "bpp": metrics.bpp(bits, h, w), "mlp_madds": model.mlp_madds(), "seconds": round(seconds, 1),
           "measured_from": "files in " + folder, **metrics.evaluate(ref, decoded),
           "filtered_4tap_psnr": filtered.four_tap(ref, decoded), "config": cfg}
    rec["run_id"] = log_run(rec)
    print(summary_line(rec))
    if args.two_decoders:  # the same files, decoded with the cheap decoder
        loaded.use_aux = True
        small = loaded.decode_image()
        rec2 = {k: v for k, v in rec.items() if k != "run_id"}  # its own line and its own id (r0937 and r1039 were written with the first record's id)
        rec2 = {**rec2, "name": cfg["name"] + "_small", "decoder": "small", "mlp_madds": loaded.aux_madds(),
                **metrics.evaluate(ref, small), "filtered_4tap_psnr": filtered.four_tap(ref, small)}
        rec2["run_id"] = log_run(rec2)
        print(summary_line(rec2))
    print("wrote %s: %d bytes counted (%.3f bpp), compression time %.0f s" % (folder, bits // 8, rec["bpp"], seconds))


if __name__ == "__main__":
    main()
