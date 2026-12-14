"""Codec A's mip chain with a free choice of latent grids (P19). The headline codec is ntc/mips.py and does not change.

ntc/mips.py has one grid per pair of mip levels: half the resolution of the even level, 8 channels, 2 bits.
Here a pair of levels reads a LIST of grids ("layers"). Each layer has its own resolution, channel count and bit depth:

  {"shift": 1, "ch": 8, "bits": 2, "low_bits": 4}                  the headline layout: a cell covers 2x2 texels of the even level
  {"shift": 2, "ch": 12, "bits": 4, "low_bits": 4, "blend": True}  a coarser grid: a cell covers 4x4 texels; fewer, more exact numbers

shift      the grid of the pair (2j, 2j+1) is size >> (2j + shift) on a side
bits       bit depth in the first pair (levels 0 and 1); low_bits in every later pair (default: bits)
blend      False: the decoder reads the 4 nearest latent vectors side by side (4 x ch inputs), as ntc/mips.py does
           True:  it reads their bilinear blend (ch inputs), which is what a texture sampler returns
fine_from  (P27, optional) for example 2: the grids of the pairs 2, 3, ... (mip levels 4 and smaller) have twice the
           resolution, size >> (2j + shift - 1). A cell then covers half as many texels per side on both levels of
           the pair. These grids are small, so this costs little: about 0.07 bpp for the first layer of v2.
fine_bits  (optional) the bit depth of those finer grids (default: low_bits)

With the one layer {"shift": 1, "ch": 8, "bits": 2, "low_bits": 4} this class computes the same thing as MipCodec
(tests/test_mip_layers.py). Square power-of-two textures only.

Two more switches, both off by default. RTXNTC does both (its source, src/RegressionKernels.h):
  cfg["center"]    the decoder reads the latents as -1..1 and not as 0..1
  cfg["far_from"]  for example 2: mip levels 2 and smaller have their own decoder of the same size (mlp_far). The
                   pairs of levels have separate grids already, so the small levels then share nothing with levels
                   0 and 1, and their training cannot take quality from level 0. It costs one more set of weights.
  cfg["hidden_far"] (P24) the hidden layers of mlp_far, for example [64, 48, 32], when the decoder of levels 0 and 1
                   (cfg["hidden"]) has another size. Without the key mlp_far has cfg["hidden"]. Needs far_from.
  cfg["q8"]        (P36b) {"from": 0.5}: from that share of the training steps on, the decoders run with 8-bit integer
                   weights and 8-bit integer values between the layers (ntc/q8.py, the fast decoder of P36a). The
                   cuts of the hidden layers are measured at that step and kept in cfg["q8"]["hmax"]; a file with
                   that key is decoded with the 8-bit scheme. "whole": True: the values between the layers use the
                   whole 8-bit range (see ntc/q8.py).
  cfg["out_norm"]  the decoder's output 0..1 means "from the smallest to the largest value of this channel in the
                   material", not "from 0 to 255". The 16 numbers are stored with the weights (set_range, extra_bits).
"""
import numpy as np
import torch
import torch.nn as nn

from ntc import q8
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
        self.segments = []                                          # per layer: (first row, end row, bits per latent)
        in_dim = 0
        for i, layer in enumerate(self.layers):
            fine = layer.get("fine_from")                           # None, or the first pair with a grid of twice the resolution
            if fine is not None and fine < 1:
                raise ValueError('"fine_from" must be 1 or more: the first pair keeps its grid')
            gsize = [max(1, size >> (2 * j + layer["shift"] - (1 if fine is not None and j >= fine else 0))) for j in range(n_pairs)]
            goff = np.concatenate([[0], np.cumsum([g * g for g in gsize])])
            self.register_buffer("gsize%d" % i, torch.tensor(gsize))
            self.register_buffer("goff%d" % i, torch.tensor(goff[:-1]))
            if cfg.get("latent_init") == "normal":                  # RTXNTC's start: mean 0.5, standard deviation 0.25, kept in 0..1
                start = (0.5 + 0.25 * torch.randn(int(goff[-1]), layer["ch"])).clamp(0.0, 1.0)
            else:                                                   # the start of ntc/mips.py: near the middle
                start = 0.5 + 0.1 * (torch.rand(int(goff[-1]), layer["ch"]) - 0.5)
            self.tables.append(nn.Parameter(start))
            # The rows of the table in parts of one bit depth: the first grid, the smaller grids, the finer grids.
            low = layer.get("low_bits") or layer["bits"]
            first, total = gsize[0] * gsize[0], int(goff[-1])
            fine_row = int(goff[fine]) if fine is not None and fine < n_pairs else total
            parts = [(0, first, layer["bits"]), (first, fine_row, low), (fine_row, total, layer.get("fine_bits") or low)]
            self.segments.append([p for p in parts if p[1] > p[0]])
            steps = torch.empty((total, 1))
            for a, b, bits in self.segments[-1]:
                steps[a:b] = float(2 ** bits - 1)
            self.register_buffer("steps%d" % i, steps)              # quantization steps between 0 and 1, per row
            self.first_rows.append(first)
            in_dim += layer["ch"] * (1 if layer.get("blend") else 4)
        self.register_buffer("msize", torch.tensor([size >> k for k in range(self.n_levels)]))
        self.grids = list(self.tables)                              # the name LazyRowAdam expects
        self.frozen, self.touched = False, []
        self.ste = False                                            # True: train on the rounded latents (see ntc/mip_run.py, ste_from)
        self.mlp = make_mlp(in_dim + 12 + self.n_levels, cfg["hidden"])
        if cfg.get("he_init"):                                      # RTXNTC's start for the weights: normal, sqrt(2 / inputs), bias 0
            for m in self.mlp:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=(2.0 / m.in_features) ** 0.5)
                    nn.init.zeros_(m.bias)
        self.far_from = int(cfg.get("far_from") or 0)
        if cfg.get("hidden_far") and not self.far_from:
            raise ValueError('cfg["hidden_far"] needs cfg["far_from"]')
        self.mlp_far = make_mlp(in_dim + 12 + self.n_levels, cfg.get("hidden_far") or cfg["hidden"]) if self.far_from else None
        self.center = bool(cfg.get("center"))
        self.out_norm = bool(cfg.get("out_norm"))
        self.register_buffer("out_scale", torch.ones(8))            # out_norm: largest - smallest value of each channel, 0..1
        self.register_buffer("out_bias", torch.zeros(8))            # out_norm: smallest value of each channel
        self.aux, self.use_aux = None, False                        # no second decoder here; ntc/mip_run.py asks
        self.q8 = (cfg.get("q8") or {}).get("hmax")                 # None: float decoders. [near, far]: the 8-bit scheme
        self.q8_whole = bool((cfg.get("q8") or {}).get("whole"))

    def run_mlp(self, far, feats):
        mlp = self.mlp_far if far else self.mlp
        return mlp(feats) if self.q8 is None else q8.forward(mlp, feats, self.q8[int(far)], self.q8_whole)

    @property
    def table(self):
        return self.tables[0]                                       # ntc/mip_run.py reads the device from it

    def set_range(self, mips):
        """out_norm: take each channel's smallest and largest value over the whole reference chain (uint8 levels)."""
        lo = torch.tensor([min(int(m[..., c].min()) for m in mips) for c in range(8)], dtype=torch.float32) / 255.0
        hi = torch.tensor([max(int(m[..., c].max()) for m in mips) for c in range(8)], dtype=torch.float32) / 255.0
        # Rounded to FP16 here, because that is how the file stores them: training and decoding use the same numbers.
        self.out_bias.copy_(lo.half().float())
        self.out_scale.copy_((hi - lo).clamp(min=1.0 / 255.0).half().float())   # a constant channel keeps a small range

    def extra_bits(self):
        return 16 * 16 if self.out_norm else 0                      # the two numbers per channel, as FP16

    def decode_feats(self, feats):
        if self.mlp_far is None:
            out = self.run_mlp(False, feats)
        else:
            # The level is in the one-hot at the end of the inputs: the first far_from entries are the near levels.
            # Each texel goes through one decoder only: its own.
            near = feats[:, -self.n_levels:][:, :self.far_from].sum(1) > 0.5
            out = torch.empty(feats.shape[0], 8, device=feats.device, dtype=feats.dtype)
            if bool(near.any()):
                out[near] = self.run_mlp(False, feats[near])
            if not bool(near.all()):
                out[~near] = self.run_mlp(True, feats[~near])
        return out * self.out_scale + self.out_bias if self.out_norm else out

    def forward(self, x, y, k):
        return self.decode_feats(self.features(x, y, k))

    @staticmethod
    def cell_q(layer, j, odd):
        """Twice the side of a grid cell in texels of the level, per query: 2^(shift+1) on the even level of a pair and
        2^shift on the odd one; half of that in the pairs from fine_from on."""
        q = torch.where(odd == 1, 1 << layer["shift"], 1 << (layer["shift"] + 1))
        if layer.get("fine_from") is not None:
            q = torch.where(j >= layer["fine_from"], q // 2, q)
        return q

    def features(self, x, y, k):
        """What the decoder reads for these texels: the latents of every layer, positional encoding, one-hot level."""
        j, odd = k // 2, k % 2
        feats = []
        for i, layer in enumerate(self.layers):
            gw = getattr(self, "gsize%d" % i)[j]
            # A cell covers c x c texels of this level: 2^shift on the even level of the pair, half of that on the odd one.
            # q = 2c, so that the half texel of a finer grid (fine_from) on an odd level stays an integer.
            q = self.cell_q(layer, j, odd)
            # Top-left of the 4 cells around the texel centre, in integers: floor((x + 0.5) / c - 0.5).
            x0 = torch.div(4 * x + 2 - q, 2 * q, rounding_mode="floor")
            y0 = torch.div(4 * y + 2 - q, 2 * q, rounding_mode="floor")
            xa, xb = torch.minimum(x0.clamp(min=0), gw - 1), torch.minimum((x0 + 1).clamp(min=0), gw - 1)
            ya, yb = torch.minimum(y0.clamp(min=0), gw - 1), torch.minimum((y0 + 1).clamp(min=0), gw - 1)
            flat = getattr(self, "goff%d" % i)[j].repeat(4) + torch.cat([ya, ya, yb, yb]) * gw.repeat(4) + torch.cat([xa, xb, xa, xb])
            table = self.tables[i]
            if self.training and not self.frozen:
                rows = table.detach()[flat].requires_grad_(True)    # leaf rows for ntc/lazy_adam.py
                self.touched.append((i, flat, rows))
                st = getattr(self, "steps%d" % i)[flat]
                if self.ste:
                    rows = rows + (torch.round(rows * st) / st - rows).detach()    # the decoder sees the rounded value, the gradient goes to the latent
                else:
                    rows = rows + (torch.rand_like(rows) - 0.5) / st               # noise of one quantization step
            else:
                rows = table[flat]
            if self.center:
                rows = rows * 2.0 - 1.0
            if layer.get("blend"):
                fx = ((4 * x + 2 - q) - x0 * 2 * q).float().div(2 * q).unsqueeze(-1)   # where the texel centre is between the cells
                fy = ((4 * y + 2 - q) - y0 * 2 * q).float().div(2 * q).unsqueeze(-1)
                v00, v10, v01, v11 = rows.chunk(4)
                feats.append((v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy)
            else:
                feats += list(rows.chunk(4))
        level = torch.nn.functional.one_hot(k, self.n_levels).float()
        return torch.cat(feats + [positional_encoding(x.float(), y.float()), level], dim=-1)

    # ---- cfg["fast"] (P23): the same features and the same decoding for training, with fewer GPU calls per step. ----
    # Training reads the same levels at every step (level_batch of ntc/mip_run.py), so all that depends only on the
    # level is computed one time in fast_setup. features(), decode_feats() and the decoding of files do not change.

    @torch.no_grad()
    def fast_setup(self, k):
        """k: the level of each query of a training step, sorted by level, the same at every step."""
        if k.numel() > 1 and not bool((k[1:] >= k[:-1]).all()):
            raise ValueError("fast_setup needs the queries sorted by level")
        j, odd = k // 2, k % 2
        per_layer = []
        for i, layer in enumerate(self.layers):
            gw = getattr(self, "gsize%d" % i)[j]
            q = self.cell_q(layer, j, odd)                          # twice the cell size, as in features()
            # The quantization steps of a row: the rows of the first pair of levels have "bits", the others "low_bits"
            # (or "fine_bits" in the finer grids).
            low = float(2 ** (layer.get("low_bits") or layer["bits"]) - 1)
            st = torch.where(j == 0, float(2 ** layer["bits"] - 1), low)
            if layer.get("fine_from") is not None:
                st = torch.where(j >= layer["fine_from"], float(2 ** (layer.get("fine_bits") or layer.get("low_bits") or layer["bits"]) - 1), st)
            per_layer.append({"q": q, "two_q": 2 * q, "inv_two_q": 1.0 / (2 * q).float(), "gw_max": gw - 1,
                              "goff4": getattr(self, "goff%d" % i)[j].repeat(4), "gw4": gw.repeat(4),
                              "st": st.repeat(4).unsqueeze(1)})
        # The positional encoding has a period of 8 texels in x and in y: 64 rows hold every value it can take.
        cell = torch.arange(64, device=k.device)
        self._fast = {
            "layers": per_layer, "zero": torch.zeros((), dtype=torch.long, device=k.device),
            "posenc": positional_encoding((cell // 8).float(), (cell % 8).float()),
            "level": torch.nn.functional.one_hot(k, self.n_levels).float(),
            "n_near": int((k < self.far_from).sum()) if self.mlp_far is not None else k.numel(),   # queries of the first decoder
        }

    def fast_features(self, xy):
        """features() for the queries of fast_setup. xy: (2, N) integers, row 0 is x and row 1 is y."""
        fast = self._fast
        num = 4 * xy + 2
        feats = []
        for i, (layer, f) in enumerate(zip(self.layers, fast["layers"])):
            n = num - f["q"]
            xy0 = torch.div(n, f["two_q"], rounding_mode="floor")   # top-left of the 4 cells, x and y in one call
            (xa, ya), (xb, yb) = torch.clamp(xy0, fast["zero"], f["gw_max"]), torch.clamp(xy0 + 1, fast["zero"], f["gw_max"])
            flat = f["goff4"] + torch.cat([ya, ya, yb, yb]) * f["gw4"] + torch.cat([xa, xb, xa, xb])
            rows = self.tables[i].detach()[flat]
            if not self.frozen:
                rows.requires_grad_(True)                           # leaf rows for ntc/lazy_adam.py
                self.touched.append((i, flat, rows))
                if self.ste:
                    rows = rows + (torch.round(rows * f["st"]) / f["st"] - rows).detach()
                else:
                    rows = torch.addcdiv(rows, torch.rand_like(rows) - 0.5, f["st"])   # noise of one quantization step
            if self.center:
                rows = rows * 2.0 - 1.0
            if layer.get("blend"):
                fx, fy = ((n - xy0 * f["two_q"]) * f["inv_two_q"]).unsqueeze(-1)
                v00, v10, v01, v11 = rows.chunk(4)
                feats.append(torch.lerp(torch.lerp(v00, v10, fx), torch.lerp(v01, v11, fx), fy))
            else:
                feats += list(rows.chunk(4))
        x7, y7 = xy & 7
        return torch.cat(feats + [fast["posenc"][x7 * 8 + y7], fast["level"]], dim=-1)

    def fast_decode(self, feats):
        """decode_feats() for the queries of fast_setup: the first n_near rows are the near levels. No masks, no sync."""
        n = self._fast["n_near"]
        if n == feats.shape[0]:
            out = self.run_mlp(False, feats)
        elif n == 0:
            out = self.run_mlp(True, feats)
        else:
            out = torch.cat([self.run_mlp(False, feats[:n]), self.run_mlp(True, feats[n:])])
        return out * self.out_scale + self.out_bias if self.out_norm else out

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
        for layer, parts in zip(self.layers, self.segments):
            total += sum((b - a) * layer["ch"] * bits for a, b, bits in parts)
        return total

    def mlp_params(self):
        return sum(p.numel() for p in self.mlp.parameters()) + (sum(p.numel() for p in self.mlp_far.parameters()) if self.mlp_far is not None else 0)

    def mlp_madds(self, mlp=None):
        """Per texel. The one-hot level input is a bias lookup in a shader, so it is not counted. A blend is not counted."""
        first, total = True, 0
        for m in (mlp or self.mlp):
            if isinstance(m, nn.Linear):
                total += (m.in_features - (self.n_levels if first else 0)) * m.out_features
                first = False
        return total
