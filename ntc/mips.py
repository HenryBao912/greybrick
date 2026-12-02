"""Codec A with a full mip chain (多级渐远纹理), P10.3.

One latent grid serves TWO mip levels, as in NVIDIA's neural texture compression:
  grid 0 (1/2 of mip 0's resolution) -> mip 0 and mip 1
  grid 1 (1/8)                       -> mip 2 and mip 3, and so on down to 1x1.
On the even level each grid cell covers 2x2 texels, on the odd level exactly one texel.
All grids together hold 1 + 1/16 + 1/256 ... = 1.07x the latents of mip 0 alone.
An ordinary mip chain (ASTC) costs 1 + 1/4 + 1/16 ... = 1.33x.

One MLP decodes every level. It is told the level by a one-hot input, which in a shader
is just a different first-layer bias per level (no extra multiplies).

All grids live in ONE table of rows, so a batch that mixes levels is still one gather.
Square power-of-two textures only.
"""
import numpy as np
import torch
import torch.nn as nn

from ntc.data import SLICES, renormalize_u8
from ntc.metrics import to_u8
from ntc.model import HardGELU, positional_encoding
from ntc.quant import QLinear


def build_mips(ref_u8):
    """Reference mip chain down to 1x1: 2x2 box average of the level above, on the stored values.

    Normals are scaled back to length 1 after averaging. Every level is rounded to 8 bits,
    because that is what would be handed to any texture compressor.
    """
    mips = [ref_u8]
    while mips[-1].shape[0] > 1:
        a = mips[-1].astype(np.float64)
        a = 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])
        a = to_u8(a / 255.0)
        a[..., SLICES["normal"]] = renormalize_u8(a[..., SLICES["normal"]])
        mips.append(a)
    return mips


def make_mlp(in_dim, hidden):
    layers = []
    for h in hidden:
        layers += [QLinear(in_dim, h), HardGELU()]
        in_dim = h
    return nn.Sequential(*layers, QLinear(in_dim, 8))


class MipCodec(nn.Module):
    def __init__(self, cfg, size):
        super().__init__()
        self.cfg, self.size = cfg, size
        self.ch, self.bits = cfg["ch"], cfg["bits"]
        self.n_levels = int(np.log2(size)) + 1                      # 2048 -> levels 0..11
        self.shared = cfg.get("mip_share", True)                    # False: one grid per level (the 1.33x layout)
        n_grids = (self.n_levels + 1) // 2 if self.shared else self.n_levels
        shift = [2 * j + 1 for j in range(n_grids)] if self.shared else [j + 1 for j in range(n_grids)]
        gsize = [max(1, size >> s) for s in shift]
        goff = np.concatenate([[0], np.cumsum([g * g for g in gsize])])
        # Buffers so the lookups below run on the GPU for a whole mixed-level batch at once.
        self.register_buffer("gsize", torch.tensor(gsize))
        self.register_buffer("goff", torch.tensor(goff[:-1]))
        self.register_buffer("msize", torch.tensor([size >> k for k in range(self.n_levels)]))
        self.table = nn.Parameter(0.5 + 0.1 * (torch.rand(int(goff[-1]), self.ch) - 0.5))
        # low_bits: bit depth of every grid after the first. Those grids are 1/15 of all latents,
        # so storing them at 4 bits instead of 2 adds under 7% to the file.
        self.low_bits = cfg.get("low_bits") or self.bits
        steps = torch.full((int(goff[-1]), 1), float(2 ** self.low_bits - 1))
        steps[:gsize[0] * gsize[0]] = float(2 ** self.bits - 1)
        self.register_buffer("row_steps", steps)                    # quantization steps between 0 and 1, per row
        self.grids = [self.table]                                   # the name LazyRowAdam and run.py expect
        self.frozen, self.touched = False, []
        in_dim = 4 * self.ch + 12 + self.n_levels
        self.mlp = make_mlp(in_dim, cfg["hidden"])
        # P11: an optional second, cheap decoder that reads the same latents (one file, two decode costs).
        self.aux = make_mlp(in_dim, cfg["aux_hidden"]) if cfg.get("aux_hidden") else None
        self.use_aux = False                                        # True: decode with the cheap decoder

    def forward(self, x, y, k):
        """x, y: integer texel coordinates inside level k. k: level per query. All long (N,)."""
        return (self.aux if self.use_aux else self.mlp)(self.features(x, y, k))

    def features(self, x, y, k):
        """What a decoder reads for these texels: 4 latent vectors, positional encoding, one-hot level."""
        j = k // 2 if self.shared else k
        gw = self.gsize[j]
        # Top-left of the 4 cells to read. Done in integers so the "one cell per texel" level
        # cannot land on the wrong cell through float rounding.
        # Cell covers 2x2 texels: the same 4 cells a bilinear lookup at the texel centre would use.
        # Cell covers 1 texel (odd level of a shared grid): the texel's own cell and the next ones.
        two = (k % 2 == 0) if self.shared else torch.ones_like(k, dtype=torch.bool)
        x0 = torch.where(two, torch.div(x - 1, 2, rounding_mode="floor"), x)
        y0 = torch.where(two, torch.div(y - 1, 2, rounding_mode="floor"), y)
        xa, xb = x0.clamp(min=0), torch.minimum(x0 + 1, gw - 1)
        ya, yb = y0.clamp(min=0), torch.minimum(y0 + 1, gw - 1)
        flat = self.goff[j].repeat(4) + torch.cat([ya, ya, yb, yb]) * gw.repeat(4) + torch.cat([xa, xb, xa, xb])
        if self.training and not self.frozen:
            rows = self.table.detach()[flat].requires_grad_(True)   # leaf rows for ntc/lazy_adam.py
            self.touched.append((0, flat, rows))
            rows = rows + (torch.rand_like(rows) - 0.5) / self.row_steps[flat]  # noise of one quantization step
        else:
            rows = self.table[flat]
        level = torch.nn.functional.one_hot(k, self.n_levels).float()
        return torch.cat(list(rows.chunk(4)) + [positional_encoding(x.float(), y.float()), level], dim=-1)

    @torch.no_grad()
    def freeze(self):
        self.table.copy_(torch.round(self.table.clamp(0.0, 1.0) * self.row_steps) / self.row_steps)
        self.frozen = True

    @torch.no_grad()
    def decode_level(self, k, chunk=1 << 19):
        """Decode every texel of level k. Returns uint8 (m, m, 8)."""
        self.eval()
        m = self.size >> k
        idx = torch.arange(m * m, device=self.table.device)
        outs = [self(i % m, i // m, torch.full_like(i, k)).clamp(0, 1).cpu() for i in idx.split(chunk)]
        return to_u8(torch.cat(outs).double().numpy()).reshape(m, m, 8)

    def latent_bits(self):
        first = int(self.gsize[0]) ** 2 * self.ch
        return first * self.bits + (self.table.numel() - first) * self.low_bits

    def mlp_params(self):
        return sum(p.numel() for p in self.mlp.parameters())

    def mlp_madds(self, mlp=None):
        """Per texel. The one-hot level input is a bias lookup in a shader, so it is not counted."""
        first = True
        total = 0
        for m in (mlp or self.mlp):
            if isinstance(m, nn.Linear):
                total += (m.in_features - (self.n_levels if first else 0)) * m.out_features
                first = False
        return total
