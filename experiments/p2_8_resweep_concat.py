"""Phase 2 item 8: learned interpolation changed the picture, so repeat the bit-allocation sweep with it.

Concatenation keeps the 4 latent vectors separate, so a coarser grid or other bit depths may now win.
All rows: about 4.2 bpp, concat on the finest grid, positional encoding, noise training.
"""
from best import KW, MODEL
from common import cfg, grid, run_configs

g = lambda d, c, b: grid(d, c, b, concat=True)  # noqa: E731
run_configs([cfg("p2_8_" + name, grids, **MODEL, **KW) for name, grids in [
    ("d2c4b4", [g(2, 4, 4)]),
    ("d2c16b1", [g(2, 16, 1)]),
    ("d3c18b2", [g(3, 18, 2)]),
    ("d3c9b4", [g(3, 9, 4)]),
    ("d4c16b4", [g(4, 16, 4)]),
    ("d4c32b2", [g(4, 32, 2)]),
    ("d1c2b2", [g(1, 2, 2)]),
    ("d1c4b1", [g(1, 4, 1)]),
    ("two_d2c6b2_d4c4b4", [g(2, 6, 2), grid(4, 4, 4)]),
    ("two_d2c6b2_d4c8b2_bothconcat", [g(2, 6, 2), g(4, 8, 2)]),
]])
