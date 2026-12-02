"""The mip chain codec as real files (P10.5), in the same folder form as ntc/container.py.

  header.json   config and size (not counted in bpp)
  latents.bin   the first grid packed at its bit depth, then all smaller grids at theirs
  weights.bin   the one MLP that decodes every level
  weights_small.bin   only with two decoders (P11): the cheap MLP, which also decodes every level
One file holds the whole chain: there is no separate data per mip level.
"""
import json
import os

import numpy as np
import torch

from ntc.container import pack_bits, read_weights, stored_bits, unpack_bits, write_weights  # noqa: F401
from ntc.mips import MipCodec


def save(model, folder, weight_mode="fp16"):
    os.makedirs(folder, exist_ok=True)
    first = int(model.gsize[0]) ** 2                      # rows of the first grid
    codes = np.round((model.table.detach() * model.row_steps).cpu().numpy())  # integer code of every latent
    with open(os.path.join(folder, "latents.bin"), "wb") as f:
        f.write(pack_bits(codes[:first], model.bits))
        f.write(pack_bits(codes[first:], model.low_bits))
    write_weights(model.mlp, os.path.join(folder, "weights.bin"), weight_mode)
    if model.aux is not None:
        write_weights(model.aux, os.path.join(folder, "weights_small.bin"), weight_mode)
    with open(os.path.join(folder, "header.json"), "w") as f:
        json.dump({"cfg": model.cfg, "size": model.size, "weight_mode": weight_mode, "mip_chain": True}, f, indent=1)
    return stored_bits(folder)


@torch.no_grad()
def load(folder, device="cpu"):
    """Rebuild the decoder for every level from the files alone."""
    with open(os.path.join(folder, "header.json")) as f:
        header = json.load(f)
    model = MipCodec(header["cfg"], header["size"])
    first = int(model.gsize[0]) ** 2
    rest = model.table.shape[0] - first
    data = open(os.path.join(folder, "latents.bin"), "rb").read()
    split = (first * model.ch * model.bits + 7) // 8      # each part was padded to a whole byte
    a = unpack_bits(data[:split], model.bits, first * model.ch)
    b = unpack_bits(data[split:], model.low_bits, rest * model.ch)
    codes = np.concatenate([a, b]).astype(np.float32).reshape(-1, model.ch)
    model.table.copy_(torch.from_numpy(codes) / model.row_steps)
    read_weights(model.mlp, os.path.join(folder, "weights.bin"), header["weight_mode"])
    if model.aux is not None:
        read_weights(model.aux, os.path.join(folder, "weights_small.bin"), header["weight_mode"])
    model.frozen = True
    return model.to(device)
