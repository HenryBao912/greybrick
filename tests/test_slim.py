"""The nested decoder must be exactly the small MLP made of the top-left weights. Run: .venv/bin/python tests/test_slim.py"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.model import HardGELU  # noqa: E402
from ntc.slim import decode_slim, slim_madds  # noqa: E402


def test_slice_equals_small_mlp():
    torch.manual_seed(0)
    big = nn.Sequential(nn.Linear(44, 64), HardGELU(), nn.Linear(64, 64), HardGELU(), nn.Linear(64, 8))
    small = nn.Sequential(nn.Linear(44, 16), HardGELU(), nn.Linear(16, 16), HardGELU(), nn.Linear(16, 8))
    with torch.no_grad():
        small[0].weight.copy_(big[0].weight[:16]); small[0].bias.copy_(big[0].bias[:16])
        small[2].weight.copy_(big[2].weight[:16, :16]); small[2].bias.copy_(big[2].bias[:16])
        small[4].weight.copy_(big[4].weight[:, :16]); small[4].bias.copy_(big[4].bias)
    x = torch.rand(100, 44)
    assert torch.allclose(decode_slim(big, x, 16), small(x), atol=1e-6)
    assert torch.allclose(decode_slim(big, x, 64), big(x), atol=1e-6)  # full width = the whole MLP


def test_madds():
    big = nn.Sequential(nn.Linear(44, 64), HardGELU(), nn.Linear(64, 64), HardGELU(), nn.Linear(64, 8))
    assert slim_madds(big, 16) == 44 * 16 + 16 * 16 + 16 * 8 == 1088
    assert slim_madds(big, 64) == 7424


if __name__ == "__main__":
    test_slice_equals_small_mlp()
    test_madds()
    print("ok")
