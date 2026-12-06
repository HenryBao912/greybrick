"""Checks on the layered mip chain codec (P19). Run: .venv/bin/python tests/test_mip_layers.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import mip_layers_container, quant  # noqa: E402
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


def test_files_roundtrip_two_layers_two_decoders():
    """Save, load from the files alone, decode: the same texels on every level. The file size is the computed size."""
    torch.manual_seed(2)
    size = 64
    cfg = {"layers": [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4}, {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}],
           "hidden": [16, 12], "far_from": 2, "out_norm": True, "center": True}
    m = LayeredMipCodec(cfg, size)
    with torch.no_grad():
        for t in m.tables:
            t.copy_(torch.rand_like(t))                            # every code of every bit depth is in use
        m.out_bias.copy_(torch.linspace(0.05, 0.4, 8).half().float())    # FP16 values, as set_range gives them
        m.out_scale.copy_(torch.linspace(0.3, 0.6, 8).half().float())
    m.freeze()
    quant.quantize_mlp_(m.mlp, "fp16")
    quant.quantize_mlp_(m.mlp_far, "fp16")
    computed = m.latent_bits() + quant.mlp_bits(m.mlp, "fp16") + quant.mlp_bits(m.mlp_far, "fp16") + m.extra_bits()
    with tempfile.TemporaryDirectory() as folder:
        bits = mip_layers_container.save(m, folder, "fp16")
        assert 0 <= bits - computed < 8, (bits, computed)          # only the padding of the last byte of the latents
        again = mip_layers_container.load(folder)
        for i, t in enumerate(m.tables):
            assert torch.equal(t, again.tables[i]), "layer %d" % i
        for k in range(m.n_levels):
            assert np.array_equal(m.decode_level(k), again.decode_level(k)), "level %d" % k


def test_files_roundtrip_far_decoder_of_another_size():
    """P24, cfg["hidden_far"]: the two decoders have their own sizes, in the model, in the counts and in the files."""
    torch.manual_seed(6)
    size = 64
    layers = [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4}, {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}]
    cfg = {"layers": layers, "hidden": [16, 8], "hidden_far": [24, 12, 8], "far_from": 2}
    m = LayeredMipCodec(cfg, size)
    inputs = 4 * 6 + 4 + 12                                         # latents and positional encoding; the level is not counted
    assert m.mlp_madds() == inputs * 16 + 16 * 8 + 8 * 8
    assert m.mlp_madds(m.mlp_far) == inputs * 24 + 24 * 12 + 12 * 8 + 8 * 8
    assert [l.out_features for l in m.mlp_far if hasattr(l, "out_features")] == [24, 12, 8, 8]
    assert m.mlp_params() == sum(p.numel() for p in m.mlp.parameters()) + sum(p.numel() for p in m.mlp_far.parameters())
    same = LayeredMipCodec({**cfg, "hidden_far": None}, size)        # without the key: the far decoder has cfg["hidden"]
    assert same.mlp_madds(same.mlp_far) == same.mlp_madds()
    with torch.no_grad():
        for t in m.tables:
            t.copy_(torch.rand_like(t))
    m.freeze()
    quant.quantize_mlp_(m.mlp, "fp16")
    quant.quantize_mlp_(m.mlp_far, "fp16")
    computed = m.latent_bits() + quant.mlp_bits(m.mlp, "fp16") + quant.mlp_bits(m.mlp_far, "fp16")
    with tempfile.TemporaryDirectory() as folder:
        bits = mip_layers_container.save(m, folder, "fp16")
        assert 0 <= bits - computed < 8, (bits, computed)
        again = mip_layers_container.load(folder)
        assert again.mlp_madds(again.mlp_far) == m.mlp_madds(m.mlp_far)
        for k in range(m.n_levels):
            assert np.array_equal(m.decode_level(k), again.decode_level(k)), "level %d" % k
    try:
        LayeredMipCodec({"layers": layers, "hidden": [16, 8], "hidden_far": [8]}, size)
    except ValueError:
        return
    raise AssertionError("no error for hidden_far without far_from")


def test_finer_grids_for_the_small_levels():
    """fine_from (P27): the grids of the later pairs have twice the resolution; the cells are read by the float rule
    floor((x + 0.5) / c - 0.5) with half the cell size; the bits and the file follow; without the key nothing changes."""
    size = 128
    base = [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4}, {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}]
    fine = [{**base[0], "fine_from": 2, "fine_bits": 2}, {**base[1], "fine_from": 1}]
    cfg = {"hidden": [16, 8], "far_from": 2}
    torch.manual_seed(3)
    old, new = LayeredMipCodec({**cfg, "layers": base}, size), LayeredMipCodec({**cfg, "layers": fine}, size)
    assert old.gsize0.tolist() == [64, 16, 4, 1] and new.gsize0.tolist() == [64, 16, 8, 2]       # pairs 2 and 3 are finer
    assert old.gsize1.tolist() == [32, 8, 2, 1] and new.gsize1.tolist() == [32, 16, 4, 1]        # pairs 1, 2 and 3
    assert new.latent_bits() == 64 * 64 * 6 * 2 + 16 * 16 * 6 * 4 + (8 * 8 + 2 * 2) * 6 * 2 + 32 * 32 * 4 * 4 + (16 * 16 + 4 * 4 + 1) * 4 * 8
    assert old.latent_bits() == 64 * 64 * 6 * 2 + (16 * 16 + 4 * 4 + 1) * 6 * 4 + 32 * 32 * 4 * 4 + (8 * 8 + 2 * 2 + 1) * 4 * 8
    # The cells of every texel of every level, against the rule in floats.
    for i, layer in enumerate(fine):
        for k in range(new.n_levels):
            m = size >> k
            x = torch.arange(m)
            j, odd = torch.full_like(x, k // 2), torch.full_like(x, k % 2)
            q = LayeredMipCodec.cell_q(layer, j, odd)
            c = (2.0 ** layer["shift"]) / (2 if k % 2 else 1) / (2 if k // 2 >= layer["fine_from"] else 1)
            assert torch.equal(q.double() / 2, torch.full((m,), c, dtype=torch.float64)), (i, k)
            got = torch.div(4 * x + 2 - q, 2 * q, rounding_mode="floor")
            assert torch.equal(got, torch.floor((x.double() + 0.5) / c - 0.5).long()), (i, k)
            assert int(getattr(new, "gsize%d" % i)[k // 2]) == max(1, round(m / c)) or m / c < 1, (i, k)
    # The inputs of the levels of the first pair are the same with and without the key (same tables there).
    with torch.no_grad():
        for t_old, t_new in zip(old.tables, new.tables):
            t_old.copy_(torch.rand_like(t_old))
            t_new.copy_(torch.rand_like(t_new))
        new.tables[0][:64 * 64].copy_(old.tables[0][:64 * 64])
        new.tables[1][:32 * 32].copy_(old.tables[1][:32 * 32])
    old.eval(); new.eval()
    idx = torch.arange(size * size)
    for k in (0, 1):
        m = size >> k
        i = idx[:m * m]
        assert torch.equal(old.features(i % m, i // m, torch.full_like(i, k)), new.features(i % m, i // m, torch.full_like(i, k))), k
    # The file: every part at its own bit depth, and the same decode after a load.
    new.freeze()
    quant.quantize_mlp_(new.mlp, "fp16")
    quant.quantize_mlp_(new.mlp_far, "fp16")
    computed = new.latent_bits() + quant.mlp_bits(new.mlp, "fp16") + quant.mlp_bits(new.mlp_far, "fp16")
    with tempfile.TemporaryDirectory() as folder:
        bits = mip_layers_container.save(new, folder, "fp16")
        assert 0 <= bits - computed < 8, (bits, computed)
        again = mip_layers_container.load(folder)
        for k in range(new.n_levels):
            assert np.array_equal(new.decode_level(k), again.decode_level(k)), "level %d" % k


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
