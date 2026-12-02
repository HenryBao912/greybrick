"""Two decoders on one set of latents (P11). Run: .venv/bin/python tests/test_two_decoders.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import container, mip_container, quant  # noqa: E402
from ntc.mips import MipCodec  # noqa: E402
from ntc.two_decoders import TwoDecoderCodec  # noqa: E402

CFG = {"grids": [{"div": 2, "ch": 8, "bits": 2, "concat": True}], "posenc": True, "hidden": [64, 64],
       "act": "hardgelu", "aux_hidden": [16, 16], "noise": True, "lazy_grid": True}


def test_small_decoder_costs_1088_and_reads_the_same_latents():
    torch.manual_seed(0)
    m = TwoDecoderCodec(CFG, 32, 32)
    assert m.mlp_madds() == 7424 and m.aux_madds() == 1088
    x, y = torch.arange(10), torch.arange(10)
    m.eval()
    feats = m.features(x, y)
    assert torch.equal(m(x, y), m.mlp(feats))
    m.use_aux = True
    assert torch.equal(m(x, y), m.aux(feats))  # same features, other MLP


def test_detached_small_decoder_does_not_move_the_latents():
    """With aux_detach the small decoder's error must give the latent rows no gradient at all."""
    torch.manual_seed(0)
    m = TwoDecoderCodec(CFG, 32, 32)
    m.train()
    feats = m.features(torch.arange(10), torch.arange(10))
    (m.aux(feats.detach()) ** 2).mean().backward()
    rows = m.touched[0][2]
    assert rows.grad is None
    assert m.aux[0].weight.grad.abs().sum() > 0  # the small MLP itself still learns


def test_files_hold_both_decoders():
    torch.manual_seed(1)
    m = TwoDecoderCodec(CFG, 32, 32)
    m.freeze()
    quant.quantize_mlp_(m.mlp, "fp16")
    quant.quantize_mlp_(m.aux, "fp16")
    with tempfile.TemporaryDirectory() as folder:
        bits = container.save(m, folder, "fp16")
        assert bits == m.latent_bits() + quant.mlp_bits(m.mlp, "fp16") + quant.mlp_bits(m.aux, "fp16")
        again = container.load(folder)
        assert np.array_equal(m.decode_image(), again.decode_image())
        m.use_aux = again.use_aux = True
        assert np.array_equal(m.decode_image(), again.decode_image())


def test_chain_files_hold_both_decoders():
    torch.manual_seed(1)
    m = MipCodec({"ch": 8, "bits": 2, "low_bits": 4, "hidden": [64, 64], "aux_hidden": [16, 16]}, 64)
    m.freeze()
    quant.quantize_mlp_(m.mlp, "fp16")
    quant.quantize_mlp_(m.aux, "fp16")
    assert m.mlp_madds(m.aux) == 1088  # the one-hot level input is a bias, not a multiply
    with tempfile.TemporaryDirectory() as folder:
        bits = mip_container.save(m, folder, "fp16")
        assert bits == m.latent_bits() + quant.mlp_bits(m.mlp, "fp16") + quant.mlp_bits(m.aux, "fp16")
        again = mip_container.load(folder)
        for use_aux in (False, True):
            m.use_aux = again.use_aux = use_aux
            for k in range(m.n_levels):
                assert np.array_equal(m.decode_level(k), again.decode_level(k))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
