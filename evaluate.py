"""Decode compressed materials from their files and score them against the originals.

    .venv/bin/python evaluate.py                 # every folder under out/
    .venv/bin/python evaluate.py out/<folder>    # one folder

The material and size are read from the folder's header.json. Nothing is trained here.
"""
import glob
import json
import os
import sys

from ntc import container, metrics
from ntc.data import load_material


def evaluate_folder(folder):
    with open(os.path.join(folder, "header.json")) as f:
        header = json.load(f)
    cfg = header["cfg"]
    ref = load_material(cfg["material"], cfg.get("size"))[0]
    if header.get("mip_chain"):
        return evaluate_chain(folder, ref, header.get("layered", False))
    model = container.load(folder)
    h, w, _ = ref.shape
    bits = container.stored_bits(folder)
    print("%s\n  %dx%d  %d bytes  %.3f bpp (mip 0 only)" % (folder, w, h, bits // 8, metrics.bpp(bits, h, w)))
    for use_aux in ([False, True] if hasattr(model, "aux") else [False]):  # two decoders: score the file with each
        model.use_aux = use_aux
        res = metrics.evaluate(ref, model.decode_image())
        print("  %sPSNR dB: all %.2f | color %.2f | normal %.2f | roughness %.2f | AO %.2f | normal angle %.2f deg" % (
            "small decoder " if use_aux else "", res["psnr_all"], res["psnr_color"], res["psnr_normal"],
            res["psnr_roughness"], res["psnr_ao"], res["normal_angle_deg"]))


def evaluate_chain(folder, ref, layered=False):
    """A folder written by compress.py --mips or --recipe: score every level against the reference mips.
    layered: a file of the layered codec (v2, v3c; ntc/mip_layers_container.py), which has its own file parts."""
    from ntc import mip_container, mip_layers_container
    from ntc.mips import build_mips
    files = mip_layers_container if layered else mip_container
    model = files.load(folder)
    bits = files.stored_bits(folder) if layered else container.stored_bits(folder)
    h, w, _ = ref.shape
    print("%s\n  %dx%d  %d bytes  %.3f bpp (full mip chain)" % (folder, w, h, bits // 8, metrics.bpp(bits, h, w)))
    for use_aux in ([False, True] if model.aux is not None else [False]):  # two decoders: score the file with each
        model.use_aux = use_aux
        for k, mip in enumerate(build_mips(ref)[:6]):
            res = metrics.evaluate(mip, model.decode_level(k))
            print("  %slevel %d (%4d): all %.2f | color %.2f | normal %.2f | roughness %.2f | AO %.2f dB" % (
                "small decoder, " if use_aux else "", k, mip.shape[0], res["psnr_all"], res["psnr_color"],
                res["psnr_normal"], res["psnr_roughness"], res["psnr_ao"]))


if __name__ == "__main__":
    folders = sys.argv[1:] or sorted(os.path.dirname(p) for p in glob.glob("out/*/header.json"))
    if not folders:
        print("nothing to evaluate: run compress.py first")
    for folder in folders:
        evaluate_folder(folder)
