"""ASTC-aware latents for codec B: train the latents in the form an ASTC block can store.

In its basic mode an ASTC block stores two endpoint colors (RGBA) and one blend weight per
texel. Every texel of the block is then  color = e0 + w * (e1 - e0): all colors of a block
lie on one line segment in RGBA space. Free-form latents ignore this, so ASTC destroys them.
Here the trainable values ARE the endpoints and weights, so the texture we hand to astcenc
is one it can represent almost exactly. (astcenc may still pick richer modes; that only helps.)

planes=2 emulates ASTC's dual-plane mode: the alpha channel gets its own weight per texel.
"""
import torch
import torch.nn as nn

from ntc.model import Codec


class BlockLineCodec(Codec):
    def __init__(self, cfg, height, width):
        super().__init__(cfg, height, width)
        self.block = cfg["bl_block"]            # ASTC block size the latents are shaped for, e.g. 4
        self.baked = False                       # True once the textures are written into self.grids
        self.planes = cfg.get("bl_planes", 1)
        self.w_levels = 2 ** cfg.get("bl_weight_bits", 3) - 1
        self.e0, self.e1, self.w = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        for g in self.grids:
            gh, gw, ch = g.shape
            assert ch % 4 == 0 and gh % self.block == 0 and gw % self.block == 0
            tex = ch // 4                        # number of RGBA textures in this grid
            ends = (tex, gh // self.block, gw // self.block, 4)
            self.e0.append(nn.Parameter(0.5 + 0.2 * (torch.rand(ends) - 0.5)))
            self.e1.append(nn.Parameter(0.5 + 0.2 * (torch.rand(ends) - 0.5)))
            self.w.append(nn.Parameter(torch.rand(tex, gh, gw, self.planes)))
            g.requires_grad_(False)              # the plain grid is only filled in at the end

    def latent_params(self):
        if self.baked:
            return list(self.grids)
        return list(self.e0) + list(self.e1) + list(self.w)

    def compose(self, i):
        """Build the whole grid i (Gh, Gw, C), without noise. Used once, when training ends."""
        gh, gw, _ = self.grids[i].shape
        yy, xx = torch.meshgrid(torch.arange(gh, device=self.w[i].device), torch.arange(gw, device=self.w[i].device), indexing="ij")
        return LineTexture(self, i, noisy=False)[yy.reshape(-1), xx.reshape(-1)].reshape(gh, gw, -1)

    def latent(self, i):
        if self.baked:  # after the first freeze this is an ordinary codec with plain grids
            return super().latent(i)
        return LineTexture(self, i, noisy=self.training)

    @torch.no_grad()
    def clamp_latents(self):
        for p in self.latent_params():
            p.clamp_(0.0, 1.0)

    @torch.no_grad()
    def freeze(self):
        """Write the composed textures into the plain grids (8-bit), then behave like a normal codec."""
        if not self.baked:
            for i, g in enumerate(self.grids):
                g.copy_(self.compose(i))
            self.baked = True
        super().freeze()


class LineTexture:
    """Looks like a (Gh, Gw, C) tensor to sample_grid, but builds only the texels that are read.

    Building the whole texture from endpoints and weights at every training step is slow for
    large textures; a batch only reads a few thousand texels.
    """

    def __init__(self, codec, i, noisy):
        self.codec, self.i, self.noisy = codec, i, noisy
        self.shape = codec.grids[i].shape

    def __getitem__(self, index):
        y, x = index
        c = self.codec
        by, bx = y // c.block, x // c.block              # which block each texel is in
        e0, e1 = c.e0[self.i][:, by, bx], c.e1[self.i][:, by, bx]   # (T, N, 4) endpoint colors
        w = c.w[self.i][:, y, x]                                     # (T, N, planes) blend weights
        if self.noisy:  # weights are stored with few bits, so train them with matching noise
            w = w + (torch.rand_like(w) - 0.5) / c.w_levels
        if c.planes == 2:
            w = torch.cat([w[..., :1].expand(-1, -1, 3), w[..., 1:]], dim=-1)  # RGB share a weight, A has its own
        tex = e0 + w * (e1 - e0)                                     # every texel lies on its block's line
        return tex.permute(1, 0, 2).reshape(tex.shape[1], -1)
