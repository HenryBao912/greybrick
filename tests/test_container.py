"""Checks on the file format and weight quantization. Run: .venv/bin/python tests/test_container.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc import container, quant  # noqa: E402
from ntc.model import Codec  # noqa: E402


def test_pack_bits_roundtrip():
    rng = np.random.default_rng(0)
    for bits in (1, 2, 4, 8):
        v = rng.integers(0, 2 ** bits, 1001)
        data = container.pack_bits(v, bits)
        assert len(data) == (1001 * bits + 7) // 8  # exactly `bits` bits per value, padded to a byte
        assert np.array_equal(container.unpack_bits(data, bits, 1001), v)


def test_int8_quantization():
    w = torch.tensor([-0.5, 0.0, 0.1, 0.254])
    q, scale = quant.quantize_int8(w)
    # scale = max|w| / 127 = 0.5 / 127. The largest value maps to -127 exactly and zero stays zero.
    assert abs(scale.item() - 0.5 / 127) < 1e-9
    assert q.tolist() == [-127, 0, 25, 65]
    back = quant.dequantize_int8(q, scale)
    assert (back - w).abs().max().item() <= scale.item() / 2 + 1e-9  # error is at most half a step


def test_save_load_same_output():
    """A model rebuilt from the files alone must decode the same image, and the size must match the count."""
    cfg = {"grids": [{"div": 4, "ch": 8, "bits": 4}, {"div": 8, "ch": 4, "bits": 2}], "hidden": [16], "posenc": True}
    torch.manual_seed(0)
    m = Codec(cfg, 64, 64)
    m.freeze()
    for mode in ("fp32", "fp16", "int8"):
        ref_model = Codec(cfg, 64, 64)
        ref_model.load_state_dict(m.state_dict())
        quant.quantize_mlp_(ref_model.mlp, mode)
        with tempfile.TemporaryDirectory() as d:
            bits = container.save(m, d, weight_mode=mode)
            assert bits == m.latent_bits() + quant.mlp_bits(m.mlp, mode)
            loaded = container.load(d)
        assert np.array_equal(loaded.decode_image(), ref_model.decode_image())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all container tests passed")
