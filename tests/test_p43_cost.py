"""Checks on the arithmetic of scripts/p43_cost.py. Run: .venv/bin/python tests/test_p43_cost.py"""
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import p43_cost as cost                                               # noqa: E402
from ntc import mip_layers_container                                  # noqa: E402
from ntc.mip_layers import LayeredMipCodec                            # noqa: E402

CFG = {"layers": [{"shift": 1, "ch": 6, "bits": 2, "low_bits": 4, "fine_from": 2},
                  {"shift": 2, "ch": 4, "bits": 4, "low_bits": 8, "blend": True}],
       "hidden": [16, 8], "hidden_far": [12, 8], "far_from": 2}


def test_parts_add_up_to_the_packed_files():
    for size in (64, 256):
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as folder:
            bits = mip_layers_container.save(LayeredMipCodec(CFG, size), folder)
            sizes = {n: os.path.getsize(os.path.join(folder, n)) for n in ("latents.bin", "weights.bin", "weights_far.bin")}
        parts = cost.parts_of(CFG, size)
        top = len(parts["pairs"][0]) - 1
        assert sizes["latents.bin"] == int(np.ceil(sum(map(sum, parts["pairs"]))))
        assert sizes["weights.bin"] == parts["near"] and sizes["weights_far.bin"] == parts["far"] and parts["near"] != parts["far"]
        assert cost.kept_bytes(parts, top) == sum(sizes.values()) == bits // 8
        # level 0 only, by hand: the first grid of each layer (size/2 at 2 bits, size/4 at 4 bits) and the near decoder
        first = ((size // 2) ** 2 * 6 * 2 + (size // 4) ** 2 * 4 * 4) // 8
        assert cost.kept_bytes(parts, 0) == first + sizes["weights.bin"]


def test_far_tile_counts_against_a_walk_of_the_boxes():
    size, side = 64, 6
    for source in (0, 1):
        for level in range(source, 7):
            m = max(1, size >> level)
            for start in (0, 3, m - 1):                               # the tile with its border can cross the wrap
                texels = {((start + x) % m, (start + y) % m) for x in range(side) for y in range(side)}
                for _ in range(level - source):
                    m2 = size >> (level - _ - 1)
                    texels = {((2 * x + dx) % m2, (2 * y + dy) % m2) for x, y in texels for dx in (0, 1) for dy in (0, 1)}
                got = cost.tile_decodes(level, source, side, size)
                if level == source:                                   # its own level: the tile is decoded with its border
                    assert got == min(side, size >> level) ** 2 and len(texels) <= got
                else:
                    assert got == len(texels), (level, source, start, got, len(texels))
    assert cost.tile_decodes(1, 0) == 132 ** 2 and cost.tile_decodes(5, 0) == 2048 ** 2 and cost.tile_decodes(5, 1) == 1024 ** 2


def test_levels_of_a_frame_add_up():
    rng = np.random.default_rng(5)
    u, v = rng.uniform(-3000, 3000, (40, 50)), rng.uniform(-3000, 3000, (40, 50))
    lod = rng.uniform(-1, 12, (40, 50))
    hit = rng.uniform(size=(40, 50)) < 0.9
    keys = cost.cache_sim.tiles_of_frame(u, v, lod, hit, False)
    counts = cost.by_level(keys)
    assert len(counts) == cost.N_LEVELS and counts.sum() == len(keys)
    for k in range(cost.N_LEVELS):
        assert counts[k] == len({x for x in keys.tolist() if x >> 48 == k})
    frames = [keys[:100], keys[50:200], keys[:60]]
    assert [len(x) for x in cost.lru_keys(frames, 120)] == cost.cache_sim.lru(frames, 120)


def test_resident_memory_against_a_sum():
    for r in range(1, 7):
        texels = 0
        for k in range(r, 12):
            texels += len(range(2048 >> k)) ** 2
        assert cost.resident_bytes(r) == 8 * texels
        below = sum(8 * (2048 >> k) ** 2 for k in range(r, 5))        # levels 5 and up are the 7 cache slots
        assert cost.material_bytes(1000, r) == 1000 + 7 * 66 * 66 * 8 + below
    assert cost.material_bytes(1000) == cost.material_bytes(1000, 5) == cost.material_bytes(1000, 6)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
