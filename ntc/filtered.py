"""Quality of FILTERED lookups: what a renderer does when a texture is magnified.

Tonight's main numbers are texel-centre lookups. A real sampler usually lands between texels and
blends the 4 nearest. The hardest case is exactly half-way (all 4 weights 0.25), tested here.
  reference : bilinear blend of the 4 original texels
  "4-tap"   : decode 4 texels, then blend them (any codec can do this; it costs 4 decodes)
  "1-tap"   : codec B only. Let the texture unit blend the LATENTS, run the MLP once.
              This is the cheap path; it is only correct if the MLP behaves almost linearly
              between texels, which is what this test measures.
PSNR here is on unrounded values, because a filtered sample is never stored in 8 bits.
"""
import numpy as np
import torch

from ntc.metrics import psnr_from_mse


def blend_half(img_u8):
    """Bilinear sample half a texel down and right of every texel centre (edge clamped). Float (H, W, C)."""
    a = np.pad(img_u8.astype(np.float64) / 255.0, ((0, 1), (0, 1), (0, 0)), mode="edge")
    return 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])


def psnr_float(a, b):
    return psnr_from_mse(float(np.mean((a - b) ** 2)))


def four_tap(ref_u8, decoded_u8):
    """PSNR of blend(decoded) against blend(reference). Works for ASTC and for our codecs."""
    return psnr_float(blend_half(ref_u8), blend_half(decoded_u8))


@torch.no_grad()
def one_tap(model, ref_u8, chunk=1 << 19):
    """PSNR of one MLP evaluation at the half-way point against blend(reference)."""
    model.eval()
    h, w, _ = ref_u8.shape
    idx = torch.arange(h * w, device=model.grids[0].device)
    outs = [model((i % w).float() + 0.5, (i // w).float() + 0.5).clamp(0, 1).cpu() for i in idx.split(chunk)]
    out = torch.cat(outs).double().numpy().reshape(h, w, -1)
    return psnr_float(blend_half(ref_u8), out)
