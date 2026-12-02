"""Execution modes of the research session (P15). Run: .venv/bin/python tests/test_modes.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import cache_sim  # noqa: E402
import render_plane_quad as rq  # noqa: E402
from render_plane_trilinear import bilinear  # noqa: E402


def test_footprint_weights_sum_to_one():
    rng = np.random.default_rng(0)
    u, v, lod = rng.random((4, 6)) * 64, rng.random((4, 6)) * 64, rng.random((4, 6)) * 3
    level, x, y, w, bw = rq.footprint(u, v, lod, 7, 64)
    assert np.allclose(w.sum(axis=-1), 1.0)
    assert np.allclose(bw[..., :4].sum(axis=-1), 1.0) and np.allclose(bw[..., 4:].sum(axis=-1), 1.0)
    print("ok test_footprint_weights_sum_to_one")


def test_block_is_exact_under_magnification():
    """When the four pixels of a quad lie between the same four texel centres, the shared block gives every pixel
    its exact bilinear value (the case the published methods call zero error)."""
    rng = np.random.default_rng(1)
    tex = rng.integers(0, 256, (16, 16, 8)).astype(np.uint8)
    # One quad per texel cell: the four pixels sit at 0.6, 0.8 past texel centre 5 + 0.5, well inside one cell.
    u = np.array([[6.1, 6.3], [6.1, 6.3]])
    v = np.array([[9.1, 9.1], [9.3, 9.3]])
    shared = rq.unquads(rq.block([tex], u, v, np.zeros((1, 1), np.int64), 16))
    exact = bilinear(tex, u.ravel(), v.ravel(), 0).reshape(2, 2, 8)
    assert np.allclose(shared, exact)
    print("ok test_block_is_exact_under_magnification")


def test_block_clamps_outside_the_block():
    """A pixel outside the shared block gets the nearest edge of the block, not an extrapolation."""
    tex = np.zeros((16, 16, 8), np.uint8)
    tex[:, 8:] = 200                                        # a vertical edge between texel 7 and texel 8
    u = np.array([[6.6, 9.4], [6.6, 9.4]])                 # the quad centre is at 8.0: the block is texels 7 and 8
    v = np.full((2, 2), 4.0)
    shared = rq.unquads(rq.block([tex], u, v, np.zeros((1, 1), np.int64), 16))
    assert np.allclose(shared[0, 0], 0) and np.allclose(shared[0, 1], 200)
    print("ok test_block_clamps_outside_the_block")


def test_lru_counts_decodes():
    frames = [np.array([1, 2, 3]), np.array([2, 3, 4]), np.array([1, 2, 3])]
    assert cache_sim.lru(frames, 10) == [3, 1, 0]           # a large cache: tile 1 is still there in the last frame
    assert cache_sim.lru(frames, 3) == [3, 1, 1]            # a cache of three: tile 1 was evicted and is decoded again
    print("ok test_lru_counts_decodes")


if __name__ == "__main__":
    test_footprint_weights_sum_to_one()
    test_block_is_exact_under_magnification()
    test_block_clamps_outside_the_block()
    test_lru_counts_decodes()
