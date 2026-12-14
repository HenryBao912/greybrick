"""Checks on the fast training path of the layered codec (P23, cfg["fast"]). Run: .venv/bin/python tests/test_fast_v2.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.lazy_adam import FastRowAdam, LazyRowAdam  # noqa: E402
from ntc.mip_layers import LayeredMipCodec  # noqa: E402
from ntc.mip_run import level_batch, train_mips  # noqa: E402
from ntc.mips import build_mips  # noqa: E402

V2_SMALL = {"layers": [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4, "blend": False},
                       {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}],
            "hidden": [16, 12], "far_from": 2, "mip_head": [0.6, 0.15], "mip_decay": 2.0}


def queries(model, batch=4096, seed=5):
    k = level_batch(model, batch, 2.0, [0.6, 0.15])
    torch.manual_seed(seed)
    x = torch.minimum((torch.rand(k.shape[0]) * model.msize[k]).long(), model.msize[k] - 1)
    y = torch.minimum((torch.rand(k.shape[0]) * model.msize[k]).long(), model.msize[k] - 1)
    return x, y, k


def test_fast_features_and_decode_are_the_normal_ones():
    """In every mode of training: noise, rounded latents (ste), frozen. The noise is drawn in the same order."""
    fine = [{**V2_SMALL["layers"][0], "fine_from": 2, "fine_bits": 2}, {**V2_SMALL["layers"][1], "fine_from": 1}]   # P27
    for extra in ({}, {"center": True, "out_norm": True}, {"far_from": 0}, {"layers": fine}):
        torch.manual_seed(1)
        model = LayeredMipCodec({**V2_SMALL, **extra}, 128)
        with torch.no_grad():
            for t in model.tables:
                t.copy_(torch.rand_like(t))
            model.out_bias.copy_(torch.linspace(0.05, 0.4, 8))
            model.out_scale.copy_(torch.linspace(0.3, 0.6, 8))
        x, y, k = queries(model)
        model.fast_setup(k)
        model.train()
        for mode in ("noise", "ste", "frozen"):
            model.ste = mode == "ste"
            if mode == "frozen":
                model.freeze()
            torch.manual_seed(9)
            want = model.features(x, y, k)
            torch.manual_seed(9)
            got = model.fast_features(torch.stack([x, y]))
            assert torch.allclose(got, want, atol=1e-6), (extra, mode, float((got - want).abs().max()))
            assert torch.equal(got[:, -12 - model.n_levels:], want[:, -12 - model.n_levels:])   # positional encoding, level
            assert torch.allclose(model.fast_decode(want), model.decode_feats(want), atol=1e-6), (extra, mode)
            if mode != "frozen":                                    # the same rows are handed to the optimizer
                for (i, flat, rows), (i2, flat2, rows2) in zip(model.touched[:2], model.touched[2:]):
                    assert i == i2 and torch.equal(flat, flat2) and torch.equal(rows, rows2)
            model.touched = []


def test_fast_setup_needs_sorted_levels():
    model = LayeredMipCodec(V2_SMALL, 64)
    try:
        model.fast_setup(torch.tensor([0, 2, 1]))
    except ValueError:
        return
    raise AssertionError("no error for levels that are not sorted")


def test_fast_row_adam_is_lazy_row_adam():
    """The same gradients, also with rows that a batch reads more than once, for several steps: the same grids."""
    torch.manual_seed(4)
    a = [torch.rand(50, 6), torch.rand(20, 4)]
    b = [g.clone() for g in a]
    slow, fast = LazyRowAdam(a), FastRowAdam(b)
    for step in range(30):
        touched_a, touched_b = [], []
        for i, g in enumerate(a):
            idx = torch.randint(0, g.shape[0], (64,))
            grad = torch.randn(64, g.shape[1])
            for grids, touched in ((a, touched_a), (b, touched_b)):
                leaf = grids[i][idx].clone().requires_grad_(True)
                leaf.grad = grad.clone()
                touched.append((i, idx, leaf))
        lr = 0.06 * (1 - step / 30)
        slow.step(touched_a, lr)
        fast.step(touched_b, torch.tensor(lr) if step % 2 else lr)   # a number or a tensor
    for g, h in zip(a, b):
        assert torch.allclose(g, h, atol=1e-5), float((g - h).abs().max())


def train(cfg_extra, seed=0, size=64, steps=300):
    cfg = {**V2_SMALL, "batch": 2048, "steps": steps, "lr_grid": 0.06, "lr_mlp": 0.005, "seed": seed, **cfg_extra}
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size]
    ref = np.stack([127 + 100 * np.sin(xx / (3.0 + c) + c) * np.cos(yy / (5.0 + c)) for c in range(8)], -1)
    ref = np.clip(ref + rng.normal(0, 4, ref.shape), 0, 255).astype(np.uint8)
    mips = build_mips(ref)
    torch.manual_seed(seed)
    model = LayeredMipCodec(cfg, size)
    train_mips(model, mips, cfg)
    err = [float(((model.decode_level(k).astype(np.float64) - mips[k]) ** 2).mean()) for k in range(3)]
    return model, err


def test_fast_training_is_the_normal_training_on_the_cpu():
    """On the CPU the sums have one order, so the fast path follows the normal one: the stored latents after training
    are the same but for a few that sit on a rounding border, and the error of the decoded levels is the same.
    With rounded latents in training (ste) a small difference grows faster, so that case is compared after 20 steps."""
    for extra, steps in (({}, 300), ({"ste_from": 0.5, "freeze_at": 0.8}, 20)):
        normal, err = train(extra, steps=steps)
        for keys in ({"fast": True}, {"fast": True, "fast_adam": True}):
            fast, err_fast = train({**extra, **keys}, steps=steps)
            for t, u in zip(normal.tables, fast.tables):
                diff = float((t - u).detach().abs().mean())
                assert diff < 1e-3, (extra, keys, diff)
            for e, f in zip(err, err_fast):
                assert abs(e - f) < 0.01 * e, (extra, keys, err, err_fast)


def test_fast_training_with_8_bit_decoders_is_the_normal_one():
    """P36c: cfg["q8"] in the fast loop. The switch is at the same step, the cuts of the hidden layers are measured in
    the same way, and after 20 steps (rounding in the loop makes a small difference grow) the result is the same."""
    extra = {"q8": {"from": 0.5}}
    normal, err = train(extra, steps=20)
    for keys in ({"fast": True}, {"fast": True, "fast_adam": True}):
        fast, err_fast = train({**extra, **keys}, steps=20)
        assert fast.q8 is not None and len(fast.q8) == 2
        for a, b in zip(normal.q8, fast.q8):
            assert np.allclose(a, b, rtol=1e-3), (keys, normal.q8, fast.q8)
        for t, u in zip(normal.tables, fast.tables):
            assert float((t - u).detach().abs().mean()) < 1e-3, keys
        for e, f in zip(err, err_fast):
            assert abs(e - f) < 0.01 * e, (keys, err, err_fast)


def test_keys_need_each_other():
    for keys in ({"fast_adam": True}, {"fast": True, "fast_graph": True}):
        try:
            train(keys, steps=2)
        except ValueError:
            continue
        raise AssertionError("no error for %s" % keys)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
