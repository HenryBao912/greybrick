"""ntc/q8.py: the 8-bit decoder in PyTorch is the decoder of the shader (the numpy copy of P36a, sim_i8)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from ntc import q8  # noqa: E402
from ntc.mips import make_mlp  # noqa: E402


@torch.no_grad()
def stored(mlp, hmax, whole=False):
    """The integers of a hardened decoder, in the form that experiments/p36_fast_decode.py sim_i8 reads."""
    out, step_in, zero_in = [], 1.0 / 127.0, 0.0
    layers = q8.linears(mlp)
    for i, m in enumerate(layers):
        w_q, b_q, step_w = q8.layer_numbers(m, step_in)
        b_q = b_q + zero_in * w_q.sum(1)
        last = i == len(layers) - 1
        step_h, lo, _ = (None, 0.0, 0.0) if last else q8.codes_of(hmax[i], whole)
        zero = 0.0 if last or not whole else lo + 127.0
        out.append((w_q.numpy().astype(np.int8), b_q.numpy().astype(np.int32), (step_w.squeeze(1).numpy() * step_in).astype(np.float32),
                    np.float32(0.0 if last else 1.0 / step_h), np.float32(zero)))
        step_in, zero_in = step_h, zero
    return out


def test_torch_decoder_is_the_numpy_copy():
    import p36_fast_decode as p36
    torch.manual_seed(0)
    mlp = make_mlp(52, [64, 48, 32]).double()
    feats = torch.rand(4000, 52, dtype=torch.float64) * 2 - 1
    hmax = q8.hidden_max(mlp, feats)
    q8.harden_(mlp, hmax)
    with torch.no_grad():
        ours = q8.forward(mlp, feats, hmax).numpy()
    theirs = p36.sim_i8(feats.numpy(), stored(mlp, hmax))
    # A value on a rounding edge can fall the other way in float32; such a value moves the outputs a little.
    assert np.mean(np.abs(ours - theirs) < 1e-3) > 0.99
    assert np.abs(ours - theirs).max() < 0.2


def test_whole_range_is_the_numpy_copy_with_a_zero_point():
    import p36_fast_decode as p36
    torch.manual_seed(3)
    mlp = make_mlp(52, [64, 48, 32]).double()
    feats = torch.rand(4000, 52, dtype=torch.float64) * 2 - 1
    hmax = q8.hidden_max(mlp, feats)
    q8.harden_(mlp, hmax, True)
    with torch.no_grad():
        ours = q8.forward(mlp, feats, hmax, True).numpy()
        coarse = q8.forward(mlp, feats, hmax, False).numpy()
    layers = stored(mlp, hmax, True)
    assert all(-127 <= float(z) <= 127 for *_, z in layers) and any(float(z) != 0 for *_, z in layers)
    theirs = p36.sim_i8(feats.numpy(), layers)
    assert np.mean(np.abs(ours - theirs) < 1e-3) > 0.99 and np.abs(ours - theirs).max() < 0.2
    assert np.abs(ours - coarse).max() > 1e-4                      # the two schemes are not the same numbers


def test_harden_keeps_the_decoder():
    torch.manual_seed(1)
    mlp = make_mlp(52, [64, 48, 32]).double()
    feats = torch.rand(1000, 52, dtype=torch.float64)
    hmax = q8.hidden_max(mlp, feats)
    with torch.no_grad():
        before = q8.forward(mlp, feats, hmax)
        q8.harden_(mlp, hmax)
        after = q8.forward(mlp, feats, hmax)
        q8.harden_(mlp, hmax)
        again = q8.forward(mlp, feats, hmax)
    assert torch.allclose(before, after, atol=1e-9) and torch.allclose(after, again, atol=1e-9)


def test_gradient_reaches_the_weights():
    torch.manual_seed(2)
    mlp = make_mlp(52, [64, 48, 32])
    feats = torch.rand(256, 52)
    q8.forward(mlp, feats, q8.hidden_max(mlp, feats)).pow(2).mean().backward()
    assert all(m.weight.grad is not None and float(m.weight.grad.abs().sum()) > 0 for m in q8.linears(mlp))


def test_bits():
    mlp = make_mlp(52, [64, 48, 32])
    weights = 52 * 64 + 64 * 48 + 48 * 32 + 32 * 8
    assert q8.bits(mlp) == weights * 8 + (64 + 48 + 32 + 8) * 64 + 3 * 32


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
