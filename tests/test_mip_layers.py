"""Checks on the layered mip chain codec (P19). Run: .venv/bin/python tests/test_mip_layers.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.mip_layers import LayeredMipCodec  # noqa: E402
from ntc.mips import MipCodec  # noqa: E402

HEADLINE = {"ch": 8, "bits": 2, "low_bits": 4, "hidden": [16, 16]}
ONE_LAYER = {"layers": [{"shift": 1, "ch": 8, "bits": 2, "low_bits": 4}], "hidden": [16, 16]}


def every_texel(size, k):
    m = size >> k
    i = torch.arange(m * m)
    return i % m, i // m, torch.full_like(i, k)


def test_one_layer_is_the_headline_codec():
    size = 64
    torch.manual_seed(3)
    old = MipCodec(HEADLINE, size)
    torch.manual_seed(3)
    new = LayeredMipCodec(ONE_LAYER, size)
    assert torch.equal(old.table, new.table) and old.latent_bits() == new.latent_bits()
    assert old.mlp_params() == new.mlp_params() and old.mlp_madds() == new.mlp_madds()
    old.freeze(), new.freeze()
    assert torch.equal(old.table, new.table)                       # the same rounding, 2 bits then 4 bits
    for k in range(old.n_levels):
        assert torch.equal(old.features(*every_texel(size, k)), new.features(*every_texel(size, k))), "level %d" % k
    for k in (0, 1, 2):
        assert (old.decode_level(k) == new.decode_level(k)).all()


def test_blend_of_a_flat_grid_is_flat_and_weights_sum_to_one():
    size = 32
    model = LayeredMipCodec({"layers": [{"shift": 2, "ch": 3, "bits": 4, "blend": True}], "hidden": [8]}, size)
    model.freeze()
    with torch.no_grad():
        model.tables[0][:] = 0.4
        f = model.features(*every_texel(size, 0))[:, :3]
        assert torch.allclose(f, torch.full_like(f, 0.4), atol=1e-6)
        # A ramp along x in grid cells: the blend must give the linear ramp at the texel centres, inside the edges.
        g = size >> 2
        ramp = (torch.arange(g).float() / g).repeat(g)             # value of cell (y, x) = x / g
        model.tables[0][:g * g] = ramp.unsqueeze(-1)
        x, y, k = every_texel(size, 0)
        f = model.features(x, y, k)[:, 0]
        want = ((x.float() + 0.5) / 4 - 0.5) / g
        inside = (x >= 2) & (x < size - 2)
        assert torch.allclose(f[inside], want[inside], atol=1e-6)


def test_bits_and_inputs_of_two_layers():
    size = 64
    cfg = {"layers": [{"shift": 1, "ch": 4, "bits": 2, "low_bits": 4}, {"shift": 2, "ch": 8, "bits": 4, "blend": True}], "hidden": [8]}
    model = LayeredMipCodec(cfg, size)
    first = 32 * 32 * 4 * 2 + 16 * 16 * 8 * 4                      # the first pair of levels
    rest = (8 * 8 + 2 * 2 + 1) * 4 * 4 + (4 * 4 + 1 + 1) * 8 * 4   # the later pairs: 64 >> 3, >> 5, then 1; and 64 >> 4, then 1, 1
    assert model.latent_bits() == first + rest
    x, y, k = every_texel(size, 0)
    assert model.features(x, y, k).shape[1] == 4 * 4 + 8 + 12 + model.n_levels
    # Training mode: both tables are read and both get a gradient.
    model.touched = []
    model.train()
    out = model(x, y, k)
    out.sum().backward()
    assert len(model.touched) == 2 and all(rows.grad is not None for _, _, rows in model.touched)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
