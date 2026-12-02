"""The codec: latent feature grids (特征网格) + a tiny MLP decoder.

Input is a texel position, output is the 8 channels of the material at that texel.
The compressed file is the quantized grids plus the MLP weights. Training IS compression.

Latents live in [0, 1], like the values an 8-bit texture returns to a shader.
"""
import torch
import torch.nn as nn

from ntc.metrics import to_u8
from ntc.quant import QLinear
from ntc.slim import decode_slim


def triangle(t):
    """Triangle wave with period 1 and range [-1, 1]. Cheap in a shader (no sin)."""
    return 2.0 * torch.abs(2.0 * (t - torch.floor(t)) - 1.0) - 1.0


def positional_encoding(x, y):
    """12 values per texel: triangle waves over 8, 4 and 2 texels, in x and y, two phases each.

    The grid is coarser than the texture, so several texels share the same latents.
    This tells the MLP where inside the grid cell the texel sits.
    """
    feats = []
    for period in (8.0, 4.0, 2.0):
        for coord in (x, y):
            t = coord / period
            feats += [triangle(t), triangle(t + 0.25)]
    return torch.stack(feats, dim=-1)


def corner_indices(shape, gx, gy):
    """The 4 grid texels around float grid coordinates gx, gy. Returns (ys, xs, fx, fy).

    ys, xs hold the 4 corners one after another (4N values), so the grid is read with ONE gather.
    Order: top-left, top-right, bottom-left, bottom-right.
    """
    gh, gw = shape[0], shape[1]
    x0 = torch.floor(gx)
    y0 = torch.floor(gy)
    fx = (gx - x0).unsqueeze(-1)
    fy = (gy - y0).unsqueeze(-1)
    x0 = x0.long()
    y0 = y0.long()
    # Clamp to the edge: the same as the "clamp" sampler mode on a GPU.
    xa, xb = x0.clamp(0, gw - 1), (x0 + 1).clamp(0, gw - 1)
    ya, yb = y0.clamp(0, gh - 1), (y0 + 1).clamp(0, gh - 1)
    return torch.cat([ya, ya, yb, yb]), torch.cat([xa, xb, xa, xb]), fx, fy


def combine(rows, fx, fy, concat):
    """rows: (4N, C) latent vectors in corner order. Concat them or blend them bilinearly."""
    v00, v10, v01, v11 = rows.chunk(4)
    if concat:
        return torch.cat([v00, v10, v01, v11], dim=-1)
    top = v00 * (1 - fx) + v10 * fx
    bottom = v01 * (1 - fx) + v11 * fx
    return top * (1 - fy) + bottom * fy


def sample_grid(grid, gx, gy, concat):
    """Read a grid (Gh, Gw, C) at float grid coordinates gx, gy (one per query).

    concat=False: bilinear blend of the 4 nearest latent vectors (what a texture unit does).
    concat=True: hand all 4 vectors to the MLP and let it learn the blend (NVIDIA NTC).
    """
    ys, xs, fx, fy = corner_indices(grid.shape, gx, gy)
    return combine(grid[ys, xs], fx, fy, concat)


class HardGELU(nn.Module):
    """x * clamp(x/3 + 0.5, 0, 1): a piecewise stand-in for GELU with no exp or erf."""

    def forward(self, x):
        return x * torch.clamp(x / 3.0 + 0.5, 0.0, 1.0)


class Codec(nn.Module):
    def __init__(self, cfg, height, width):
        super().__init__()
        self.cfg, self.height, self.width = cfg, height, width
        self.noise = cfg.get("noise", False)
        self.frozen = False  # True once latents are hard-quantized and fixed
        self.touched = []    # lazy_grid only: (grid index, row indices, leaf rows) read since the last step
        self.slim_width = None  # set to 16 to decode with the small nested decoder (P11)
        self.out_ch = 7 if cfg.get("normal_xy") else 8
        self.grids = nn.ParameterList()
        in_dim = 0
        for g in cfg["grids"]:
            shape = (int(height / g["div"]), int(width / g["div"]), g["ch"])  # div may be a fraction such as 1.5
            # Start near mid-range so latents can move both ways.
            self.grids.append(nn.Parameter(0.5 + 0.1 * (torch.rand(shape) - 0.5)))
            in_dim += g["ch"] * (4 if g.get("concat") else 1)
        if cfg.get("posenc"):
            in_dim += 12
        act = {"relu": nn.ReLU, "hardgelu": HardGELU}[cfg.get("act", "relu")]
        layers = []
        for h in cfg["hidden"]:
            layers += [QLinear(in_dim, h), act()]  # QLinear is nn.Linear unless weight quantization is switched on
            in_dim = h
        layers.append(QLinear(in_dim, self.out_ch))  # no output activation
        self.mlp = nn.Sequential(*layers)

    def levels(self, i):
        return 2 ** self.cfg["grids"][i]["bits"] - 1  # number of steps between 0 and 1

    def latent(self, i):
        """The grid as the decoder sees it this step."""
        g = self.grids[i]
        if self.training and self.noise and not self.frozen:
            # Quantization-aware training (量化感知训练): rounding moves a value by up to half a
            # step, so add uniform noise of one step width. The MLP learns to tolerate it,
            # and unlike rounding, noise still lets gradients reach the latents.
            # noise_amp overrides the width: codec B uses a wider noise as a stand-in for ASTC's error.
            g = g + (torch.rand_like(g) - 0.5) * self.cfg.get("noise_amp", 1.0 / self.levels(i))
        return g

    def latent_params(self):
        """The tensors the optimizer trains as latents (a subclass may store them in another form)."""
        return list(self.grids)

    @torch.no_grad()
    def clamp_latents(self):
        for g in self.grids:
            g.clamp_(0.0, 1.0)

    @torch.no_grad()
    def freeze(self):
        """Round every latent to its stored bit depth and stop training the grids."""
        for i, g in enumerate(self.grids):
            g.copy_(torch.round(g.clamp(0.0, 1.0) * self.levels(i)) / self.levels(i))
            g.requires_grad_(False)
        self.frozen = True

    def forward(self, x, y):
        """x, y: integer texel coordinates (long tensors). Returns (N, out_ch)."""
        feats = self.features(x, y)
        # slim_width (P11): decode with only the first units of each hidden layer, see ntc/slim.py.
        return decode_slim(self.mlp, feats, self.slim_width) if self.slim_width else self.mlp(feats)

    def features(self, x, y):
        """Everything the MLP reads for these texels: latent vectors, then the positional encoding."""
        u = (x.float() + 0.5) / self.width   # texel centre in [0, 1]
        v = (y.float() + 0.5) / self.height
        feats = []
        # lazy_grid (P10.1): read only the rows this batch needs, as a leaf tensor, and let
        # ntc/lazy_adam.py update just those rows. Noise then also goes on those rows only.
        lazy = self.cfg.get("lazy_grid") and self.training and not self.frozen
        for i, g in enumerate(self.cfg["grids"]):
            grid = self.grids[i] if lazy else self.latent(i)
            # Same mapping a GPU uses: grid texel k has its centre at (k + 0.5) / size.
            ys, xs, fx, fy = corner_indices(grid.shape, u * grid.shape[1] - 0.5, v * grid.shape[0] - 0.5)
            if lazy:
                flat = ys * grid.shape[1] + xs
                rows = grid.detach().view(-1, grid.shape[2])[flat].requires_grad_(True)
                self.touched.append((i, flat, rows))
                if self.noise:
                    rows = rows + (torch.rand_like(rows) - 0.5) * self.cfg.get("noise_amp", 1.0 / self.levels(i))
            else:
                rows = grid[ys, xs]
            feats.append(combine(rows, fx, fy, g.get("concat", False)))
        if self.cfg.get("posenc"):
            feats.append(positional_encoding(x.float(), y.float()))
        return torch.cat(feats, dim=-1)

    @torch.no_grad()
    def decode_image(self, chunk=1 << 19):
        """Decode every texel. Returns uint8 (H, W, 8), the same form as the reference."""
        self.eval()
        dev = self.grids[0].device
        idx = torch.arange(self.height * self.width, device=dev)
        outs = [self(i % self.width, i // self.width).clamp(0, 1).cpu() for i in idx.split(chunk)]
        out = torch.cat(outs).double().numpy()
        if self.out_ch == 7:
            out = rebuild_normal_z(out)
        return to_u8(out).reshape(self.height, self.width, 8)

    def latent_bits(self):
        return sum(g.numel() * self.cfg["grids"][i]["bits"] for i, g in enumerate(self.grids))

    def mlp_params(self):
        return sum(p.numel() for p in self.mlp.parameters())

    def mlp_madds(self):
        """Multiply-adds per texel (乘加次数): one per weight of every Linear layer."""
        return sum(m.in_features * m.out_features for m in self.mlp if isinstance(m, nn.Linear))


def rebuild_normal_z(out7):
    """(N, 7) [color3, nx, ny, rough, ao] -> (N, 8) with z = sqrt(1 - x^2 - y^2), all in [0, 1] encoding."""
    import numpy as np
    xy = out7[:, 3:5] * 2.0 - 1.0
    z = np.sqrt(np.clip(1.0 - np.sum(xy * xy, axis=1, keepdims=True), 0.0, 1.0))
    return np.concatenate([out7[:, :5], z * 0.5 + 0.5, out7[:, 5:]], axis=1)
