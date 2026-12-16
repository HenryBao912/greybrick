"""Checks on the map weights of the mip chain training (P41, cfg["map_weights"]). Run: .venv/bin/python tests/test_map_weights.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.mip_layers import LayeredMipCodec  # noqa: E402
from ntc.mip_run import train_mips  # noqa: E402
from ntc.mips import build_mips  # noqa: E402

SMALL = {"layers": [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4, "blend": False}, {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}],
         "hidden": [16, 12], "far_from": 2, "mip_head": [0.6, 0.15], "mip_decay": 2.0, "batch": 4096, "lr_grid": 0.06, "lr_mlp": 0.005}
EQUAL = {"color": 1.0, "normal": 1.0, "roughness": 1.0, "ao": 1.0}


def trained(weights, steps):
    mips = build_mips(np.random.default_rng(0).integers(0, 256, (128, 128, 8), dtype=np.uint8))
    cfg = {**SMALL, "steps": steps, "map_weights": weights}
    torch.manual_seed(1)
    model = LayeredMipCodec(cfg, 128)
    train_mips(model, mips, cfg)
    return model, mips[0]


def test_equal_weights_are_no_weights():
    a, b = trained(None, 30)[0].state_dict(), trained(EQUAL, 30)[0].state_dict()
    assert all(torch.equal(a[key], b[key]) for key in a)


def test_a_weight_moves_the_error_away_from_its_map():
    def mse(weights):
        model, ref = trained(weights, 600)
        d = (np.asarray(model.decode_level(0), np.float64) - ref) / 255.0
        return (d ** 2).mean((0, 1))
    plain, heavy = mse(None), mse({**EQUAL, "normal": 8.0})
    assert heavy[3:6].mean() < 0.95 * plain[3:6].mean() and heavy[[0, 1, 2, 6, 7]].mean() > plain[[0, 1, 2, 6, 7]].mean()


def test_the_fast_loop_refuses_weights():
    try:
        mips = build_mips(np.zeros((128, 128, 8), np.uint8))
        train_mips(LayeredMipCodec(SMALL, 128), mips, {**SMALL, "steps": 1, "fast": True, "map_weights": EQUAL})
    except ValueError:
        return
    raise AssertionError("the fast loop took map weights and would have ignored them")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
