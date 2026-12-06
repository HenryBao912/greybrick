"""The layered mip chain codec (ntc/mip_layers.py) as real files, in the folder form of ntc/mip_container.py.

  header.json       config and size (not counted in bpp)
  latents.bin       every grid as one stream of bits: for each layer, its first grid at `bits` per value, then its
                    smaller grids at `low_bits` per value (and, with fine_from, the finer grids at `fine_bits`).
                    No padding between the parts; the end is padded to a byte.
  weights.bin       the decoder of the near levels (all levels when there is one decoder)
  weights_far.bin   only with far_from: the decoder of the small levels
  range.bin         only with out_norm: the smallest value and the range of each of the 8 channels, 16 FP16 numbers
The counted size is the size of the three .bin files with data in them (stored_bits).
"""
import json
import os

import numpy as np
import torch

from ntc.container import read_weights, write_weights
from ntc.mip_layers import LayeredMipCodec

PARTS = ("latents.bin", "weights.bin", "weights_far.bin", "range.bin")


def _to_bits(codes, bits):
    """Unsigned ints below 2**bits -> a flat array of 0 and 1, `bits` per value, most significant bit first."""
    v = codes.reshape(-1).astype(np.uint32)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    return ((v[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)


def _from_bits(stream, bits, count):
    place = (1 << np.arange(bits - 1, -1, -1)).astype(np.int64)
    return (stream[:count * bits].reshape(count, bits).astype(np.int64) * place).sum(axis=1)


def stored_bits(folder):
    return sum(os.path.getsize(os.path.join(folder, name)) * 8 for name in PARTS if os.path.exists(os.path.join(folder, name)))


def save(model, folder, weight_mode="fp16"):
    os.makedirs(folder, exist_ok=True)
    for name in PARTS:                                              # a folder from an earlier run must not add to the size
        if os.path.exists(os.path.join(folder, name)):
            os.remove(os.path.join(folder, name))
    stream = []
    for i, (table, parts) in enumerate(zip(model.tables, model.segments)):
        codes = np.round((table.detach() * getattr(model, "steps%d" % i)).cpu().numpy())   # integer code of every latent
        for a, b, bits in parts:                                    # the first grid, the smaller grids, the finer grids (P27)
            stream.append(_to_bits(codes[a:b], bits))
    with open(os.path.join(folder, "latents.bin"), "wb") as f:
        f.write(np.packbits(np.concatenate(stream)).tobytes())
    write_weights(model.mlp, os.path.join(folder, "weights.bin"), weight_mode)
    if model.mlp_far is not None:
        write_weights(model.mlp_far, os.path.join(folder, "weights_far.bin"), weight_mode)
    if model.out_norm:
        np.concatenate([model.out_bias.cpu().numpy(), model.out_scale.cpu().numpy()]).astype("<f2").tofile(os.path.join(folder, "range.bin"))
    with open(os.path.join(folder, "header.json"), "w") as f:
        json.dump({"cfg": model.cfg, "size": model.size, "weight_mode": weight_mode, "mip_chain": True, "layered": True}, f, indent=1)
    return stored_bits(folder)


@torch.no_grad()
def load(folder, device="cpu"):
    """Rebuild the decoder for every level from the files alone."""
    with open(os.path.join(folder, "header.json")) as f:
        header = json.load(f)
    model = LayeredMipCodec(header["cfg"], header["size"])
    stream = np.unpackbits(np.frombuffer(open(os.path.join(folder, "latents.bin"), "rb").read(), dtype=np.uint8))
    at = 0
    for i, (layer, table, segments) in enumerate(zip(model.layers, model.tables, model.segments)):
        ch, parts = layer["ch"], []
        for a, b, bits in segments:
            parts.append(_from_bits(stream[at:], bits, (b - a) * ch))
            at += (b - a) * ch * bits
        codes = np.concatenate(parts).astype(np.float32).reshape(-1, ch)
        table.copy_(torch.from_numpy(codes) / getattr(model, "steps%d" % i))
    read_weights(model.mlp, os.path.join(folder, "weights.bin"), header["weight_mode"])
    if model.mlp_far is not None:
        read_weights(model.mlp_far, os.path.join(folder, "weights_far.bin"), header["weight_mode"])
    if model.out_norm:
        both = np.fromfile(os.path.join(folder, "range.bin"), dtype="<f2").astype(np.float32)
        model.out_bias.copy_(torch.from_numpy(both[:8]))
        model.out_scale.copy_(torch.from_numpy(both[8:]))
    model.frozen = True
    return model.to(device)
