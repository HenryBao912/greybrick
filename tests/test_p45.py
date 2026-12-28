"""The memory model of P45 against docs/unity-demo.md ("GPU memory (u0065, u0066)", the ASTC cache, computed, eight materials of
the first recipe), and the block grid that all tiles of a level share."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "experiments"), os.path.join(ROOT, "unity", "Checks")]

import astc_blocks as ab  # noqa: E402
import p45_cache_flip as p45  # noqa: E402

assert p45.SLOT == 13872 and p45.PASSING == 1627648 and p45.per_material() == 2588784
for tiles, computed in ((628, 30.66), (1256, 39.48), (2512, 56.80)):               # 2.41 MB of latents and weights a material
    got = (8 * p45.per_material(2.41e6) + p45.cache_bytes(tiles)) / 1e6
    assert abs(got - computed) < 0.3, (tiles, got, computed)
assert p45.break_even(4266238) == 22 and p45.break_even(3.42e6) == 45 and p45.break_even(2.5e6) is None
assert p45.break_even(3734538) == 32 and p45.break_even(3734537) == 33             # the gate, one byte apart

assert p45.break_even(3811882) == 30 and p45.break_even(3811882, more=129600) == 31  # the run, also found by separate code

rival = 3811882                                                                    # exact, from the Unity source (found by Codex)
assert [round(n * rival - p45.allocated(n)) for n in (30, 31, 32)] == [-7636, 1145958, 2466016]
assert p45.corrected(rival) == 31 and p45.corrected(rival, more=129600) == 31 and p45.most_tiles(32, rival) == (2680, 2656)
assert 0 < p45.allocated(30) - 30 * p45.per_material() - p45.cache_bytes(2512) == 36464

rng = np.random.default_rng(0)                                                     # one tile by itself = its part of the level
p45.SIZE = 128
level = np.kron(rng.integers(0, 256, (16, 16, 8)), np.ones((8, 8, 1), int)).astype(np.uint8) ^ rng.integers(0, 16, (128, 128, 8), dtype=np.uint8)
whole = [p45.inner(d) for _, d in p45.encoded(level)]
rows = np.arange(62, 130) % 128                                                    # tile (1, 1) with its border, wrapped
tile = level[rows][:, rows]
alone = ab.from_blocks(ab.decode_rgb(*ab.encode_rgb(ab.to_blocks(tile[..., :3]))), 68, 68)[2:-2, 2:-2]
assert np.array_equal(alone, whole[0][64:, 64:])
alone = ab.from_blocks(ab.decode_la(*ab.encode_la(ab.to_blocks(tile[..., [7, 6]]))), 68, 68)[2:-2, 2:-2]
assert np.array_equal(alone, whole[2][64:, 64:])
print("test_p45: ok")
