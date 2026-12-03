"""Codec A's mip chain with a free choice of latent grids (P19). The headline codec is ntc/mips.py and does not change.

ntc/mips.py has one grid per pair of mip levels: half the resolution of the even level, 8 channels, 2 bits.
Here a pair of levels reads a LIST of grids ("layers"). Each layer has its own resolution, channel count and bit depth:

  {"shift": 1, "ch": 8, "bits": 2, "low_bits": 4}                  the headline layout: a cell covers 2x2 texels of the even level
  {"shift": 2, "ch": 12, "bits": 4, "low_bits": 4, "blend": True}  a coarser grid: a cell covers 4x4 texels; fewer, more exact numbers

shift      the grid of the pair (2j, 2j+1) is size >> (2j + shift) on a side
bits       bit depth in the first pair (levels 0 and 1); low_bits in every later pair (default: bits)
blend      False: the decoder reads the 4 nearest latent vectors side by side (4 x ch inputs), as ntc/mips.py does
           True:  it reads their bilinear blend (ch inputs), which is what a texture sampler returns

With the one layer {"shift": 1, "ch": 8, "bits": 2, "low_bits": 4} this class computes the same thing as MipCodec
(tests/test_mip_layers.py). Square power-of-two textures only.
"""
import numpy as np
import torch
import torch.nn as nn

from ntc.metrics import to_u8
from ntc.mips import make_mlp
from ntc.model import positional_encoding


class LayeredMipCodec(nn.Module):
    def __init__(self, cfg, size):
        super().__init__()
        self.cfg, self.size, self.layers = cfg, size, cfg["layers"]
        self.n_levels = int(np.log2(size)) + 1
        n_pairs = (self.n_levels + 1) // 2
        self.tables = nn.ParameterList()
        self.first_rows = []
        in_dim = 0
        for i, layer in enumerate(self.layers):
            gsize = [max(1, size >> (2 * j + layer["shift"])) for j in range(n_pairs)]
            goff = np.concatenate([[0], np.cumsum([g * g for g in gsize])])
            self.register_buffer("gsize%d" % i, torch.tensor(gsize))
            self.register_buffer("goff%d" % i, torch.tensor(goff[:-1]))
            self.tables.append(nn.Parameter(0.5 + 0.1 * (torch.rand(int(goff[-1]), layer["ch"]) - 0.5)))
            steps = torch.full((int(goff[-1]), 1), float(2 ** (layer.get("low_bits") or layer["bits"]) - 1))
            steps[:gsize[0] * gsize[0]] = float(2 ** layer["bits"] - 1)
            self.register_buffer("steps%d" % i, steps)              # quantization steps between 0 and 1, per row
            self.first_rows.append(gsize[0] * gsize[0])
            in_dim += layer["ch"] * (1 if layer.get("blend") else 4)
        self.register_buffer("msize", torch.tensor([size >> k for k in range(self.n_levels)]))
        self.grids = list(self.tables)                              # the name LazyRowAdam expects
        self.frozen, self.touched = False, []
        self.mlp = make_mlp(in_dim + 12 + self.n_levels, cfg["hidden"])
        self.aux, self.use_aux = None, False                        # no second decoder here; ntc/mip_run.py asks

    @property
    def table(self):
        return self.tables[0]                                       # ntc/mip_run.py reads the device from it

    def forward(self, x, y, k):
        return self.mlp(self.features(x, y, k))

    def features(self, x, y, k):
        """What the decoder reads for these texels: the latents of every layer, positional encoding, one-hot level."""
        j, odd = k // 2, k % 2
        feats = []
        for i, layer in enumerate(self.layers):
            gw = getattr(self, "gsize%d" % i)[j]
            # A cell covers c x c texels of this level: 2^shift on the even level of the pair, half of that on the odd one.
            c = torch.where(odd == 1, 1 << (layer["shift"] - 1), 1 << layer["shift"])
            # Top-left of the 4 cells around the texel centre, in integers: floor((x + 0.5) / c - 0.5).
            x0 = torch.div(2 * x + 1 - c, 2 * c, rounding_mode="floor")
            y0 = torch.div(2 * y + 1 - c, 2 * c, rounding_mode="floor")
            xa, xb = torch.minimum(x0.clamp(min=0), gw - 1), torch.minimum((x0 + 1).clamp(min=0), gw - 1)
            ya, yb = torch.minimum(y0.clamp(min=0), gw - 1), torch.minimum((y0 + 1).clamp(min=0), gw - 1)
            flat = getattr(self, "goff%d" % i)[j].repeat(4) + torch.cat([ya, ya, yb, yb]) * gw.repeat(4) + torch.cat([xa, xb, xa, xb])
            table = self.tables[i]
            if self.training and not self.frozen:
                rows = table.detach()[flat].requires_grad_(True)    # leaf rows for ntc/lazy_adam.py
                self.touched.append((i, flat, rows))
                rows = rows + (torch.rand_like(rows) - 0.5) / getattr(self, "steps%d" % i)[flat]  # noise of one quantization step
            else:
                rows = table[flat]
            if layer.get("blend"):
                fx = ((2 * x + 1 - c) - x0 * 2 * c).float().div(2 * c).unsqueeze(-1)   # where the texel centre is between the cells
                fy = ((2 * y + 1 - c) - y0 * 2 * c).float().div(2 * c).unsqueeze(-1)
                v00, v10, v01, v11 = rows.chunk(4)
                feats.append((v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy)
            else:
                feats += list(rows.chunk(4))
        level = torch.nn.functional.one_hot(k, self.n_levels).float()
        return torch.cat(feats + [positional_encoding(x.float(), y.float()), level], dim=-1)

    @torch.no_grad()
    def freeze(self):
        for i, table in enumerate(self.tables):
            steps = getattr(self, "steps%d" % i)
            table.copy_(torch.round(table.clamp(0.0, 1.0) * steps) / steps)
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
        total = 0
        for layer, table, first in zip(self.layers, self.tables, self.first_rows):
            total += first * layer["ch"] * layer["bits"] + (table.shape[0] - first) * layer["ch"] * (layer.get("low_bits") or layer["bits"])
        return total

    def mlp_params(self):
        return sum(p.numel() for p in self.mlp.parameters())

    def mlp_madds(self, mlp=None):
        """Per texel. The one-hot level input is a bias lookup in a shader, so it is not counted. A blend is not counted."""
        first, total = True, 0
        for m in (mlp or self.mlp):
            if isinstance(m, nn.Linear):
                total += (m.in_features - (self.n_levels if first else 0)) * m.out_features
                first = False
        return total
