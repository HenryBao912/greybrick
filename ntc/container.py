"""Write and read a compressed material as real files, so the size is measured and not only computed.

A compressed material is a folder:
  header.json      the config needed to rebuild the decoder (not counted in bpp, like the 16-byte .astc header)
  latents.bin      codec A: every latent packed at its bit depth
  latent_*.astc    codec B: the latent textures as ASTC files
  weights.bin      the MLP weights as FP32, FP16 or INT8
  weights_small.bin  only with two decoders (P11): the second, cheap MLP that reads the same latents
"""
import glob
import json
import os
import shutil

import numpy as np
import torch

from ntc import astc, quant
from ntc.model import Codec

NP_TYPE = {"fp32": np.float32, "fp16": np.float16, "int8": np.int8}


def pack_bits(values, bits):
    """Unsigned ints below 2**bits -> bytes, exactly `bits` bits per value."""
    v = values.reshape(-1).astype(np.uint32)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    return np.packbits(((v[:, None] >> shifts) & 1).astype(np.uint8)).tobytes()


def unpack_bits(data, bits, count):
    b = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:count * bits].reshape(count, bits)
    place = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint32)
    return (b * place).sum(axis=1)


def write_weights(mlp, path, weight_mode):
    """Every weight and bias of the MLP, in layer order, at the chosen width."""
    with open(path, "wb") as f:
        for p in mlp.parameters():
            w = p.detach().cpu()
            if weight_mode == "int8":
                q, scale = quant.quantize_int8(w)
                f.write(np.float32(scale.item()).tobytes())  # the scale is part of the stored data
                f.write(q.numpy().tobytes())
            else:
                f.write(w.numpy().astype(NP_TYPE[weight_mode]).tobytes())


@torch.no_grad()
def read_weights(mlp, path, mode):
    data = open(path, "rb").read()
    pos = 0
    for p in mlp.parameters():
        scale = 1.0
        if mode == "int8":
            scale = float(np.frombuffer(data[pos:pos + 4], dtype=np.float32)[0])
            pos += 4
        nbytes = p.numel() * np.dtype(NP_TYPE[mode]).itemsize
        w = np.frombuffer(data[pos:pos + nbytes], dtype=NP_TYPE[mode]).astype(np.float32) * scale
        p.copy_(torch.from_numpy(w.copy()).reshape(p.shape))
        pos += nbytes


def save(model, folder, weight_mode="fp32", astc_files=None):
    """astc_files: for codec B, the .astc files of the latent textures in grid order."""
    os.makedirs(folder, exist_ok=True)
    header = {"cfg": model.cfg, "height": model.height, "width": model.width, "weight_mode": weight_mode,
              "latents": "astc" if astc_files else "packed"}
    if astc_files:
        for i, src in enumerate(astc_files):
            shutil.copy(src, os.path.join(folder, "latent_%02d.astc" % i))
    else:
        with open(os.path.join(folder, "latents.bin"), "wb") as f:
            for i, g in enumerate(model.grids):
                levels = np.round(g.detach().cpu().numpy() * model.levels(i))
                f.write(pack_bits(levels, model.cfg["grids"][i]["bits"]))
    write_weights(model.mlp, os.path.join(folder, "weights.bin"), weight_mode)
    if getattr(model, "aux", None) is not None:
        write_weights(model.aux, os.path.join(folder, "weights_small.bin"), weight_mode)
    with open(os.path.join(folder, "header.json"), "w") as f:
        json.dump(header, f, indent=1)
    return stored_bits(folder)


def stored_bits(folder):
    """Bits counted in bpp: latents + weights. ASTC files without their 16-byte header."""
    bits = os.path.getsize(os.path.join(folder, "weights.bin")) * 8
    small = os.path.join(folder, "weights_small.bin")
    if os.path.exists(small):
        bits += os.path.getsize(small) * 8
    packed = os.path.join(folder, "latents.bin")
    if os.path.exists(packed):
        bits += os.path.getsize(packed) * 8
    for a in glob.glob(os.path.join(folder, "latent_*.astc")):
        bits += astc.astc_bits(a)
    return bits


def load(folder, device="cpu"):
    """Rebuild the decoder from the files alone."""
    with open(os.path.join(folder, "header.json")) as f:
        header = json.load(f)
    if header["cfg"].get("aux_hidden"):
        from ntc.two_decoders import TwoDecoderCodec
        model = TwoDecoderCodec(header["cfg"], header["height"], header["width"])
    else:
        model = Codec(header["cfg"], header["height"], header["width"])
    with torch.no_grad():
        if header["latents"] == "astc":
            files = sorted(glob.glob(os.path.join(folder, "latent_*.astc")))
            k = 0
            for g in model.grids:
                texs = []
                for _ in range(g.shape[-1] // 4):
                    png = files[k][:-5] + "_dec.png"
                    astc.decode(files[k], png, "linear")
                    from PIL import Image
                    texs.append(np.asarray(Image.open(png).convert("RGBA"), dtype=np.float32) / 255.0)
                    k += 1
                g.copy_(torch.from_numpy(np.concatenate(texs, axis=-1)))
        else:
            data = open(os.path.join(folder, "latents.bin"), "rb").read()
            pos = 0
            for i, g in enumerate(model.grids):
                bits = header["cfg"]["grids"][i]["bits"]
                nbytes = (g.numel() * bits + 7) // 8
                levels = unpack_bits(data[pos:pos + nbytes], bits, g.numel())
                g.copy_(torch.from_numpy(levels.astype(np.float32) / model.levels(i)).reshape(g.shape))
                pos += nbytes
        read_weights(model.mlp, os.path.join(folder, "weights.bin"), header["weight_mode"])
        if header["cfg"].get("aux_hidden"):
            read_weights(model.aux, os.path.join(folder, "weights_small.bin"), header["weight_mode"])
    model.frozen = True
    for g in model.grids:
        g.requires_grad_(False)
    return model.to(device)
