"""The 8-bit integer decoder of P36 in PyTorch, for training and for scoring (P36b).

The scheme is the one that shader/vk_decode_fast.comp runs in modes 2 and 3 (the fast way of P36a):
  input code       q = round(x * 127), x in [-1, 1]
  a layer          acc[j] = bias_q[j] + sum_i w_q[j][i] * q[i]       w_q: 8-bit integers, one step per row (largest |w| / 127)
                   y[j]   = acc[j] * step of row j * step of the inputs
  a hidden layer   h = HardGELU(y), cut at hmax;  q_next = round(h / (hmax / 127))
  the last layer   the outputs are y
hmax is one number per hidden layer: the largest value of that layer on a sample of texels at the moment the 8-bit
arithmetic is switched on (calibrate). It is stored with the weights.

whole (P36b, second round). HardGELU gives values from -0.375 to hmax, so the codes above use the range -16..127 and
not -127..127. With whole=True the 255 codes cover -0.375..hmax: the step is (hmax + 0.375) / 254, and the code is
round(h / step) - z, where z (the zero point) is a whole number that is stored with the layer. The next layer adds
z * (the sum of its w_q row) to its bias_q, so the shader does one more subtraction and nothing else.

In training, every rounding is a straight-through estimator: the forward pass uses the rounded number, and the
gradient goes to the full-precision number as if the rounding were not there.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ste(x, rounded):
    return x + (rounded - x).detach()


def linears(mlp):
    return [m for m in mlp if isinstance(m, nn.Linear)]


def layer_numbers(m, step_in):
    """The stored numbers of one layer: w_q (NO x NI), bias_q (NO), the step of each row (NO x 1)."""
    step_w = m.weight.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127.0
    w_q = torch.round(m.weight / step_w)
    b_q = torch.round(m.bias / (step_w.squeeze(1) * step_in))
    return w_q, b_q, step_w


LOW = -0.375                                              # the least value of HardGELU


def codes_of(hmax, whole):
    """(step, least code, largest code) of the values after a hidden layer, before the zero point is taken off."""
    if not whole:
        return hmax / 127.0, -127.0, 127.0
    step = (hmax - LOW) / 254.0
    lo = float(round(LOW / step))
    return step, lo, lo + 254.0


def forward(mlp, feats, hmax, whole=False):
    """The decode of one decoder with the 8-bit scheme. hmax: the cut of each hidden layer."""
    x = _ste(feats, torch.round(feats * 127.0).clamp(-127.0, 127.0) / 127.0)
    step_in = 1.0 / 127.0
    layers = linears(mlp)
    for i, m in enumerate(layers):
        w_q, b_q, step_w = layer_numbers(m, step_in)
        w = _ste(m.weight, w_q * step_w)
        b = _ste(m.bias, b_q * step_w.squeeze(1) * step_in)
        y = F.linear(x, w, b)
        if i == len(layers) - 1:
            return y
        h = (y * torch.clamp(y / 3.0 + 0.5, 0.0, 1.0)).clamp(max=hmax[i])       # HardGELU of ntc/model.py, then the cut
        step_h, lo, hi = codes_of(hmax[i], whole)
        x = _ste(h, torch.round(h / step_h).clamp(lo, hi) * step_h)
        step_in = step_h


@torch.no_grad()
def hidden_max(mlp, feats):
    """The largest value after each hidden layer, with the weights as they are (no rounding)."""
    x, out = feats, []
    for m in linears(mlp)[:-1]:
        y = F.linear(x, m.weight, m.bias)
        x = y * torch.clamp(y / 3.0 + 0.5, 0.0, 1.0)
        out.append(float(x.max()))
    return out


@torch.no_grad()
def calibrate(model, per_level=65536, seed=0):
    """hmax of both decoders of a LayeredMipCodec: [near, far] (far is None with one decoder). The sample: up to
    per_level random texels of every level that the decoder is used on. The latents are read without noise."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    dev = model.table.device
    out = []
    for far in (False, True):
        mlp = model.mlp_far if far else model.mlp
        if mlp is None:
            out.append(None)
            continue
        levels = [k for k in range(model.n_levels) if (model.far_from and k >= model.far_from) == far] if model.mlp_far is not None else list(range(model.n_levels))
        feats = []
        for k in levels:
            s = model.size >> k
            idx = torch.randperm(s * s, generator=gen)[:per_level].to(dev)
            feats.append(model.features(idx % s, torch.div(idx, s, rounding_mode="floor"), torch.full_like(idx, k)))
        out.append(hidden_max(mlp, torch.cat(feats)))
    model.train(was_training)
    return out


@torch.no_grad()
def harden_(mlp, hmax, whole=False):
    """Overwrite the weights with the values that the stored integers give. forward() of the result reads the same
    integers again, so the file and the trained decoder are the same decoder."""
    step_in = 1.0 / 127.0
    layers = linears(mlp)
    for i, m in enumerate(layers):
        w_q, b_q, step_w = layer_numbers(m, step_in)
        m.weight.copy_(w_q * step_w)
        m.bias.copy_(b_q * step_w.squeeze(1) * step_in)
        if i < len(layers) - 1:
            step_in = codes_of(hmax[i], whole)[0]


def bits(mlp):
    """Stored bits of one decoder in this scheme: 8 per weight, a 32-bit integer per bias, a 32-bit step per row,
    and a 32-bit hmax per hidden layer."""
    layers = linears(mlp)
    return sum(m.weight.numel() * 8 + m.out_features * 64 for m in layers) + 32 * (len(layers) - 1)
