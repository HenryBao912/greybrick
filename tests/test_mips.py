"""Checks on the mip chain codec and the row-wise optimizer. Run: .venv/bin/python tests/test_mips.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import mip_container, quant  # noqa: E402
from ntc.lazy_adam import LazyRowAdam  # noqa: E402
from ntc.mips import MipCodec, build_mips  # noqa: E402
from ntc.model import corner_indices  # noqa: E402


def test_build_mips_is_a_box_average():
    ref = np.zeros((4, 4, 8), dtype=np.uint8)
    ref[:2, :2, 0] = [[10, 20], [30, 40]]          # top-left 2x2 block of channel 0, mean 25
    ref[..., 5] = 255                              # normal pointing straight up stays straight up
    mips = build_mips(ref)
    assert [m.shape[0] for m in mips] == [4, 2, 1]
    assert mips[1][0, 0, 0] == 25 and mips[1][1, 1, 0] == 0
    assert mips[2][0, 0, 0] == 6                   # (25 + 0 + 0 + 0) / 4 = 6.25 -> 6


def test_level_0_reads_the_same_cells_as_the_plain_codec():
    size, grid = 64, 32
    x = torch.arange(size)
    u = (x.float() + 0.5) / size
    _, xs, _, _ = corner_indices((grid, grid), u * grid - 0.5, u * grid - 0.5)
    x0 = torch.div(x - 1, 2, rounding_mode="floor")
    assert torch.equal(xs[:size], x0.clamp(min=0)) and torch.equal(xs[size:2 * size], (x0 + 1).clamp(max=grid - 1))


def test_shared_layout_sizes_and_bits():
    m = MipCodec({"ch": 8, "bits": 2, "hidden": [16, 16]}, 64)
    assert m.gsize.tolist() == [32, 8, 2, 1]       # grid 0 for levels 0-1, grid 1 for 2-3, ...
    assert m.latent_bits() == (32 * 32 + 8 * 8 + 2 * 2 + 1) * 8 * 2
    m4 = MipCodec({"ch": 8, "bits": 2, "low_bits": 4, "hidden": [16, 16]}, 64)
    assert m4.latent_bits() == 32 * 32 * 8 * 2 + (8 * 8 + 2 * 2 + 1) * 8 * 4
    for k in range(m.n_levels):
        assert m.decode_level(k).shape == (64 >> k, 64 >> k, 8)
    m4.freeze()                                    # small grids land on 4-bit values, grid 0 on 2-bit values
    assert torch.allclose(m4.table[:1024] * 3, torch.round(m4.table[:1024] * 3), atol=1e-5)
    assert torch.allclose(m4.table[1024:] * 15, torch.round(m4.table[1024:] * 15), atol=1e-5)


def test_lazy_adam_first_step_matches_adam_and_sums_duplicates():
    torch.manual_seed(0)
    grid = torch.nn.Parameter(torch.rand(2, 3, 4) * 0.5 + 0.25)   # 6 rows of 4 values
    twin = torch.nn.Parameter(grid.detach().clone())
    idx = torch.tensor([0, 1, 2, 3, 4, 5, 2])                     # row 2 is read twice
    target = torch.rand(7, 4)
    lazy = LazyRowAdam([grid])
    rows = grid.detach().view(-1, 4)[idx].requires_grad_(True)
    ((rows - target) ** 2).sum().backward()
    lazy.step([(0, idx, rows)], lr=0.01)
    opt = torch.optim.Adam([twin], lr=0.01)
    ((twin.view(-1, 4)[idx] - target) ** 2).sum().backward()      # autograd sums the two reads of row 2
    opt.step()
    assert torch.allclose(grid, twin, atol=1e-6)


def test_chain_files_roundtrip():
    """Save, load from the files alone, decode: same texels. And the file size is the computed size."""
    torch.manual_seed(1)
    m = MipCodec({"ch": 8, "bits": 2, "low_bits": 4, "hidden": [16, 16]}, 64)
    m.freeze()
    quant.quantize_mlp_(m.mlp, "fp16")
    with tempfile.TemporaryDirectory() as folder:
        bits = mip_container.save(m, folder, "fp16")
        assert bits == m.latent_bits() + quant.mlp_bits(m.mlp, "fp16")
        again = mip_container.load(folder)
        for k in range(m.n_levels):
            assert np.array_equal(m.decode_level(k), again.decode_level(k))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
