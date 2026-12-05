# codec A v2 on the 30 benchmark materials: v2 and the headline recipe, RTXNTC and ASTC -exhaustive, full mip chain, 2048

Materials: the 30 picks of `textures/bench30/selection.json`. Codec A: seed 0. This is NOT a clean test: the benchmark results of the headline recipe on these materials were known when v2 was designed. The settings of v2 were chosen on the eight development materials only, and no setting was changed after the first v2 run on these materials. The clean test is `results/figures/reserves_table.md`.

## The primary outcome

Codec A v2 minus RTXNTC (INT8 weights), level 0, at v2's chain memory, RTXNTC on a straight line between two rates.
**30 of 30 materials: median +1.10 dB, mean +0.98 dB, range -0.95 to +2.37 dB. v2 above on 25, RTXNTC above on 3, level (under 0.2 dB) on 2.**
Materials without the records of this comparison: none.

codec A v2: 4.597 chain bpp, seeds 0, batch 65536, trained on cuda:0, torch 2.15.0+cu132, scored from its files.
codec A, headline recipe: 4.565 chain bpp, seeds 0, batch 16384, trained on cuda:0, torch 2.15.0+cu132, scored from its files.
RTXNTC: LibNTC version: 0.10.1 HEAD-a8dca62 | Tools version:  main-8311b54, on NVIDIA GeForce RTX 4080, 100000 training steps, seed 1, six rates, our mip chain. Each .ntc file is scored two times through the same Vulkan path, with the INT8 and with the FP8 weights.
ASTC: astcenc -exhaustive, the best of all 540 block-size mixes of the five texture layouts.
All methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Rules: the docstring of `scripts/reserves_report.py`.

## Summary

| | materials | range | median | mean | wins |
|---|---|---|---|---|---|
| codec A v2 minus RTXNTC (INT8), level 0 at its own chain memory | 30 of 30 | -0.95 to +2.37 dB | +1.10 dB | +0.98 dB | above on 25, RTXNTC above on 3, level on 2; levels 0 to 5 above RTXNTC: 141 of 180 |
| RTXNTC (INT8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 30 of 30 | 0.74x to 1.61x | 1.26x | 1.27x | |
| codec A v2 minus RTXNTC (FP8), level 0 at its own chain memory | 30 of 30 | -0.63 to +2.47 dB | +1.27 dB | +1.16 dB | above on 26, RTXNTC above on 2, level on 2; levels 0 to 5 above RTXNTC: 148 of 180 |
| RTXNTC (FP8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 30 of 30 | 0.82x to 1.64x | 1.36x | 1.33x | |
| codec A v2 against ASTC: level 0 at equal chain memory | 30 of 30 | +2.30 to +11.49 dB | +4.91 dB | +5.25 dB | above ASTC on 30 of 30; levels 0 to 5 above ASTC, all seeds: 180 of 180 |
| ASTC memory for the level-0 quality of codec A v2 | 30 of 30 | 1.56x to 6.96x | 2.61x | 2.81x | 1 of the ratios are lower bounds |
| codec A, headline recipe minus RTXNTC (INT8), level 0 at its own chain memory | 30 of 30 | -4.57 to +2.20 dB | -0.82 dB | -0.82 dB | above on 10, RTXNTC above on 17, level on 3; levels 0 to 5 above RTXNTC: 99 of 180 |
| RTXNTC (INT8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 30 of 30 | 0.40x to 1.57x | 0.81x | 0.87x | |
| codec A, headline recipe minus RTXNTC (FP8), level 0 at its own chain memory | 30 of 30 | -4.23 to +2.31 dB | -0.70 dB | -0.64 dB | above on 11, RTXNTC above on 17, level on 2; levels 0 to 5 above RTXNTC: 103 of 180 |
| RTXNTC (FP8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 30 of 30 | 0.40x to 1.60x | 0.83x | 0.90x | |
| codec A, headline recipe against ASTC: level 0 at equal chain memory | 30 of 30 | -0.71 to +10.05 dB | +3.18 dB | +3.42 dB | above ASTC on 29 of 30; levels 0 to 5 above ASTC, all seeds: 179 of 180 |
| ASTC memory for the level-0 quality of codec A, headline recipe | 30 of 30 | 0.90x to 7.01x | 2.08x | 2.17x | 1 of the ratios are lower bounds |
| v2 minus the headline recipe, level 0 (v2 has 4.597 chain bpp, the headline 4.565) | 30 of 30 | +0.20 to +3.79 dB | +1.85 dB | +1.83 dB | |

codec A v2 minus RTXNTC (INT8) by mip level, median (mean), 30 materials: level 0 +1.10 (+0.98); level 1 +0.53 (+0.43); level 2 +1.30 (+1.82); level 3 +2.79 (+3.11); level 4 -1.93 (-1.19); level 5 +5.82 (+6.00).
codec A, headline recipe minus RTXNTC (INT8) by mip level, median (mean), 30 materials: level 0 -0.82 (-0.82); level 1 -1.01 (-1.11); level 2 +0.01 (+0.33); level 3 +1.45 (+1.82); level 4 -3.84 (-3.16); level 5 +4.12 (+4.37).
v2 minus the headline recipe by mip level, median (mean), 30 materials: level 0 +1.85 (+1.83); level 1 +1.53 (+1.56); level 2 +1.36 (+1.50); level 3 +1.39 (+1.33); level 4 +2.15 (+2.00); level 5 +1.69 (+1.67).
v2 minus the headline recipe by map at level 0, median (mean): color +1.72 (+1.68); normal +1.90 (+1.92); roughness +1.94 (+1.85); ao +2.32 (+2.23).
A memory ratio with > or with "at most" or "over" is a bound; the ranges, medians and means use the bound.

## Per material: codec A v2 (4.597 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of seed 0 (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | Leather | 41.04 (c0083) | 0.00 | 39.00 | +2.04 | +2.09 | +2.04 +0.79 +1.36 +1.72 -0.53 +2.81 | 5 of 6 | 1.61x (7.41 bpp) | v2 |
| PavingStones035 | PavingStones | 36.47 (c0084) | 0.00 | 35.58 | +0.89 | +1.02 | +0.89 +0.63 +4.27 +2.96 +2.10 +8.29 | 6 of 6 | 1.26x (5.78 bpp) | v2 |
| Bricks113B | Bricks | 36.85 (c0085) | 0.00 | 36.00 | +0.85 | +0.97 | +0.85 +0.10 -0.04 +1.80 -5.08 +3.90 | 4 of 6 | 1.26x (5.77 bpp) | v2 |
| Rock061 | Rock | 40.07 (c0086) | 0.00 | 38.67 | +1.40 | +1.59 | +1.40 +0.30 +0.23 +2.48 -5.57 +2.67 | 5 of 6 | 1.38x (6.36 bpp) | v2 |
| RoofingTiles011B | RoofingTiles | 41.32 (c0087) | 0.00 | 41.26 | +0.06 | +0.27 | +0.06 -1.20 -0.30 +2.44 -4.31 +6.26 | 3 of 6 | 1.02x (4.68 bpp) | level |
| Snow010C | Snow | 37.96 (c0088) | 0.00 | 36.83 | +1.14 | +1.33 | +1.14 +1.77 +3.23 +3.54 -0.87 +8.59 | 5 of 6 | 1.24x (5.72 bpp) | v2 |
| Tiles099 | Tiles | 41.42 (c0089) | 0.00 | 41.04 | +0.37 | +0.95 | +0.37 +0.27 +4.96 +8.70 +9.71 +13.48 | 6 of 6 | 1.10x (5.08 bpp) | v2 |
| PavingStones036 | PavingStones | 30.46 (c0090) | 0.00 | 28.81 | +1.65 | +1.77 | +1.65 +1.29 +2.01 +3.34 -0.52 +8.39 | 5 of 6 | 1.49x (6.84 bpp) | v2 |
| PaintedMetal009 | PaintedMetal | 31.88 (c0091) | 0.00 | 29.98 | +1.90 | +1.96 | +1.90 +1.67 +1.11 +3.14 -1.22 +5.97 | 5 of 6 | 1.56x (7.17 bpp) | v2 |
| Concrete044D | Concrete | 36.83 (c0092) | 0.00 | 35.64 | +1.19 | +1.29 | +1.19 +0.83 +1.32 +0.79 -3.87 +1.68 | 5 of 6 | 1.37x (6.30 bpp) | v2 |
| PavingStones020 | PavingStones | 40.13 (c0093) | 0.00 | 38.71 | +1.42 | +1.53 | +1.42 +0.04 +1.27 +3.45 -3.47 +4.65 | 5 of 6 | 1.37x (6.30 bpp) | v2 |
| PaintedBricks005 | PaintedBricks | 35.06 (c0094) | 0.00 | 33.41 | +1.65 | +1.81 | +1.65 +1.01 +1.24 +2.37 -2.65 +4.36 | 5 of 6 | 1.46x (6.73 bpp) | v2 |
| Planks022 | Planks | 34.04 (c0095) | 0.00 | 32.06 | +1.97 | +2.11 | +1.97 +1.49 +4.24 +3.27 +1.40 +9.15 | 6 of 6 | 1.58x (7.25 bpp) | v2 |
| PavingStones148 | PavingStones | 33.40 (c0096) | 0.00 | 31.94 | +1.47 | +1.61 | +1.47 +0.86 +0.72 +1.97 -4.40 +4.70 | 5 of 6 | 1.41x (6.47 bpp) | v2 |
| PavingStones107 | PavingStones | 32.46 (c0097) | 0.00 | 30.48 | +1.97 | +2.04 | +1.97 +1.44 +3.99 +2.38 +1.17 +6.77 | 6 of 6 | 1.58x (7.27 bpp) | v2 |
| Bricks016 | Bricks | 39.91 (c0098) | 0.00 | 39.08 | +0.83 | +1.06 | +0.83 -0.37 +0.58 +3.68 -1.74 +6.47 | 4 of 6 | 1.21x (5.57 bpp) | v2 |
| Rust008 | Rust | 39.23 (c0099) | 0.00 | 38.05 | +1.17 | +1.25 | +1.17 +0.48 +0.11 +2.12 -3.24 +4.15 | 5 of 6 | 1.33x (6.13 bpp) | v2 |
| Asphalt026B | Asphalt | 33.47 (c0100) | 0.00 | 31.10 | +2.37 | +2.47 | +2.37 +1.77 +2.66 +0.77 +1.10 +5.66 | 6 of 6 | 1.60x (7.34 bpp) | v2 |
| Tiles135B | Tiles | 41.30 (c0101) | 0.00 | 40.84 | +0.46 | +0.75 | +0.46 -0.06 +1.66 +2.81 -0.64 +7.14 | 4 of 6 | 1.10x (5.06 bpp) | v2 |
| WoodFloor024 | WoodFloor | 44.24 (c0102) | 0.00 | 44.45 | -0.21 | -0.06 | -0.21 -0.39 +2.22 +2.77 -0.36 +5.50 | 3 of 6 | 0.96x (4.39 bpp) | RTXNTC |
| Ground094B | Ground | 43.59 (c0103) | 0.00 | 43.17 | +0.43 | +0.68 | +0.43 +0.06 +1.26 +3.09 -3.08 +8.66 | 5 of 6 | 1.10x (5.04 bpp) | v2 |
| Tiles108 | Tiles | 48.63 (c0104) | 0.00 | 48.00 | +0.63 | +0.91 | +0.63 +1.00 +6.41 +7.52 +5.85 +10.77 | 6 of 6 | 1.13x (5.19 bpp) | v2 |
| Fabric081A | Fabric | 43.13 (c0105) | 0.00 | 42.98 | +0.15 | +0.14 | +0.15 +0.75 +4.34 +4.71 +5.06 +6.13 | 6 of 6 | 1.09x (5.03 bpp) | level |
| WoodChips001 | WoodChips | 36.31 (c0106) | 0.00 | 35.26 | +1.05 | +1.30 | +1.05 -0.10 -0.25 +5.38 -2.12 +3.12 | 3 of 6 | 1.26x (5.80 bpp) | v2 |
| PaintedBricks003 | PaintedBricks | 41.81 (c0107) | 0.00 | 39.72 | +2.09 | +2.25 | +2.09 +1.38 +2.53 +0.89 -3.46 +2.41 | 5 of 6 | 1.50x (6.88 bpp) | v2 |
| Tiles114 | Tiles | 42.25 (c0108) | 0.00 | 43.20 | -0.95 | -0.63 | -0.95 -1.85 +1.66 +4.39 -0.33 +8.33 | 3 of 6 | 0.74x (3.39 bpp) | RTXNTC |
| Rocks020 | Rocks | 33.35 (c0109) | 0.00 | 31.87 | +1.47 | +1.66 | +1.47 +0.58 +0.11 +2.31 -5.37 +4.70 | 5 of 6 | 1.38x (6.34 bpp) | v2 |
| DiamondPlate006A | DiamondPlate | 48.10 (c0110) | 0.00 | 48.91 | -0.81 | -0.46 | -0.81 -1.42 -0.73 +4.23 -3.10 +3.38 | 2 of 6 | 0.83x (3.80 bpp) | RTXNTC |
| Tiles136C | Tiles | 40.16 (c0111) | 0.00 | 39.82 | +0.34 | +0.45 | +0.34 -0.17 +1.26 +2.30 -2.96 +6.63 | 4 of 6 | 1.08x (4.99 bpp) | v2 |
| Tiles135C | Tiles | 39.39 (c0112) | 0.00 | 39.03 | +0.36 | +0.57 | +0.36 -0.17 +1.10 +1.89 -3.11 +5.16 | 4 of 6 | 1.08x (4.95 bpp) | v2 |

## Per material: codec A, headline recipe (4.565 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of seed 0 (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | Leather | 40.48 (r1774) | 0.00 | 38.96 | +1.51 | +1.57 | +1.51 +1.13 +0.77 +2.23 -1.00 +2.77 | 5 of 6 | 1.44x (6.57 bpp) | headline |
| PavingStones035 | PavingStones | 35.41 (r1777) | 0.00 | 35.55 | -0.14 | -0.01 | -0.14 -0.21 +1.36 +0.85 -1.10 +5.82 | 3 of 6 | 0.96x (4.40 bpp) | level |
| Bricks113B | Bricks | 35.27 (r1786) | 0.00 | 35.98 | -0.71 | -0.59 | -0.71 -1.50 -0.93 +1.47 -6.36 +3.15 | 2 of 6 | 0.82x (3.74 bpp) | RTXNTC |
| Rock061 | Rock | 37.36 (r1795) | 0.00 | 38.64 | -1.28 | -1.09 | -1.28 -2.44 -0.98 +1.68 -6.59 +2.61 | 2 of 6 | 0.73x (3.32 bpp) | RTXNTC |
| RoofingTiles011B | RoofingTiles | 38.32 (r1804) | 0.00 | 41.24 | -2.92 | -2.71 | -2.92 -4.36 -1.78 +0.54 -6.34 +4.04 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Snow010C | Snow | 36.77 (r1813) | 0.00 | 36.79 | -0.02 | +0.18 | -0.02 +0.74 +2.28 +4.00 -2.36 +7.73 | 4 of 6 | 1.00x (4.55 bpp) | level |
| Tiles099 | Tiles | 38.94 (r1822) | 0.00 | 41.02 | -2.08 | -1.50 | -2.08 -1.14 +1.88 +5.00 +6.04 +9.89 | 4 of 6 | 0.59x (2.71 bpp) | RTXNTC |
| PavingStones036 | PavingStones | 29.71 (r1831) | 0.00 | 28.78 | +0.93 | +1.05 | +0.93 +0.65 +0.93 +2.51 -2.76 +6.75 | 5 of 6 | 1.24x (5.64 bpp) | headline |
| PaintedMetal009 | PaintedMetal | 30.64 (r1840) | 0.00 | 29.95 | +0.69 | +0.75 | +0.69 +0.41 +0.13 +2.05 -2.92 +4.29 | 5 of 6 | 1.13x (5.18 bpp) | headline |
| Concrete044D | Concrete | 36.34 (r1849) | 0.00 | 35.62 | +0.72 | +0.82 | +0.72 +0.64 +1.00 +1.18 -4.41 +1.72 | 5 of 6 | 1.19x (5.45 bpp) | headline |
| PavingStones020 | PavingStones | 37.76 (r1858) | 0.00 | 38.68 | -0.93 | -0.82 | -0.93 -2.13 -0.39 +1.68 -5.52 +3.19 | 2 of 6 | 0.80x (3.67 bpp) | RTXNTC |
| PaintedBricks005 | PaintedBricks | 33.59 (r1867) | 0.00 | 33.37 | +0.22 | +0.37 | +0.22 -0.27 +0.38 +1.28 -4.21 +2.76 | 4 of 6 | 1.04x (4.77 bpp) | headline |
| Planks022 | Planks | 32.64 (r1876) | 0.00 | 32.03 | +0.60 | +0.74 | +0.60 +0.33 +2.57 +0.79 -1.19 +6.18 | 5 of 6 | 1.13x (5.14 bpp) | headline |
| PavingStones148 | PavingStones | 32.00 (r1885) | 0.00 | 31.91 | +0.09 | +0.24 | +0.09 -0.57 -0.11 +1.58 -5.90 +4.13 | 3 of 6 | 1.02x (4.67 bpp) | level |
| PavingStones107 | PavingStones | 32.01 (r1894) | 0.00 | 30.45 | +1.57 | +1.63 | +1.57 +1.33 +2.89 +1.20 -1.29 +4.22 | 5 of 6 | 1.45x (6.60 bpp) | headline |
| Bricks016 | Bricks | 37.06 (r1903) | 0.00 | 39.05 | -1.99 | -1.76 | -1.99 -3.12 -1.32 +2.19 -3.97 +4.90 | 2 of 6 | 0.65x (2.95 bpp) | RTXNTC |
| Rust008 | Rust | 38.24 (r1912) | 0.00 | 38.02 | +0.21 | +0.29 | +0.21 -0.32 -0.14 +2.63 -3.71 +4.28 | 3 of 6 | 1.05x (4.80 bpp) | headline |
| Asphalt026B | Asphalt | 33.27 (r1921) | 0.00 | 31.06 | +2.20 | +2.31 | +2.20 +1.92 +1.84 +1.26 -0.18 +6.06 | 5 of 6 | 1.57x (7.16 bpp) | headline |
| Tiles135B | Tiles | 39.05 (r1930) | 0.00 | 40.81 | -1.76 | -1.47 | -1.76 -2.22 -0.21 +0.74 -3.40 +4.17 | 2 of 6 | 0.70x (3.20 bpp) | RTXNTC |
| WoodFloor024 | WoodFloor | 41.59 (r1939) | 0.00 | 44.42 | -2.83 | -2.68 | -2.83 -2.92 +0.19 +0.54 -3.17 +2.89 | 3 of 6 | 0.55x (2.52 bpp) | RTXNTC |
| Ground094B | Ground | 41.05 (r1948) | 0.00 | 43.14 | -2.09 | -1.84 | -2.09 -2.39 -0.50 +1.27 -5.26 +6.65 | 2 of 6 | 0.62x (2.81 bpp) | RTXNTC |
| Tiles108 | Tiles | 46.09 (r1957) | 0.00 | 47.97 | -1.88 | -1.60 | -1.88 -0.87 +2.62 +3.42 +2.47 +6.18 | 4 of 6 | 0.62x (2.84 bpp) | RTXNTC |
| Fabric081A | Fabric | 41.69 (r1966) | 0.00 | 42.96 | -1.27 | -1.29 | -1.27 +0.93 +2.45 +3.29 +2.52 +4.12 | 5 of 6 | 0.66x (3.03 bpp) | RTXNTC |
| WoodChips001 | WoodChips | 33.49 (r1975) | 0.00 | 35.23 | -1.74 | -1.50 | -1.74 -2.39 -1.42 +4.06 -2.97 +2.90 | 2 of 6 | 0.70x (3.20 bpp) | RTXNTC |
| PaintedBricks003 | PaintedBricks | 40.66 (r1984) | 0.00 | 39.68 | +0.98 | +1.13 | +0.98 +0.62 +1.82 +1.12 -4.26 +2.43 | 5 of 6 | 1.15x (5.27 bpp) | headline |
| Tiles114 | Tiles | 39.59 (r1993) | 0.00 | 43.18 | -3.58 | -3.26 | -3.58 -3.68 -1.45 +1.43 -4.05 +5.11 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Rocks020 | Rocks | 31.23 (r2002) | 0.00 | 31.85 | -0.62 | -0.44 | -0.62 -1.61 -0.85 +1.28 -6.59 +3.75 | 2 of 6 | 0.85x (3.88 bpp) | RTXNTC |
| DiamondPlate006A | DiamondPlate | 44.31 (r2011) | 0.00 | 48.88 | -4.57 | -4.23 | -4.57 -4.90 -2.28 +2.86 -5.33 +1.32 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Tiles136C | Tiles | 37.94 (r2020) | 0.00 | 39.80 | -1.86 | -1.75 | -1.86 -2.59 -0.35 +0.35 -5.28 +3.96 | 2 of 6 | 0.63x (2.89 bpp) | RTXNTC |
| Tiles135C | Tiles | 37.03 (r2029) | 0.00 | 39.00 | -1.97 | -1.76 | -1.97 -2.41 -0.37 +0.10 -5.58 +3.02 | 2 of 6 | 0.64x (2.93 bpp) | RTXNTC |

## Per material: against ASTC -exhaustive, the best of five layouts

| material | v2 level 0 | ASTC level 0 at v2's chain memory | that ASTC mix | v2 over ASTC | ASTC memory for v2's quality | levels 0 to 5 above ASTC, per seed | headline level 0 | headline over ASTC | ASTC memory for the headline's quality |
|---|---|---|---|---|---|---|---|---|---|
| Leather034D | 41.04 | 34.05 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +6.99 | 3.62x | 6 | 40.48 | +6.43 | 3.58x |
| PavingStones035 | 36.47 | 31.70 | color+AO, normal XY+roughness: 10x10 8x8 | +4.76 | 2.90x | 6 | 35.41 | +3.70 | 2.46x |
| Bricks113B | 36.85 | 33.92 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.94 | 2.20x | 6 | 35.27 | +1.35 | 1.54x |
| Rock061 | 40.07 | 35.22 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +4.85 | 2.79x | 6 | 37.36 | +2.15 | 1.68x |
| RoofingTiles011B | 41.32 | 39.03 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.30 | 1.88x | 6 | 38.32 | -0.71 | 0.90x |
| Snow010C | 37.96 | 33.52 | color+roughness, normal XY+AO: 8x8 10x10 | +4.44 | 2.07x | 6 | 36.77 | +3.25 | 1.88x |
| Tiles099 | 41.42 | 32.11 | color+AO, normal XY+roughness: 8x8 10x10 | +9.31 | 3.16x | 6 | 38.94 | +6.84 | 2.14x |
| PavingStones036 | 30.46 | 26.14 | color+AO, normal XY+roughness: 10x10 8x8 | +4.32 | 2.44x | 6 | 29.71 | +3.56 | 2.25x |
| PaintedMetal009 | 31.88 | 25.83 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +6.05 | 3.48x | 6 | 30.64 | +4.81 | 2.92x |
| Concrete044D | 36.83 | 33.53 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.30 | 2.33x | 6 | 36.34 | +2.81 | 2.21x |
| PavingStones020 | 40.13 | 35.17 | color+roughness, normal XY+AO: 10x10 8x8 | +4.97 | 2.44x | 6 | 37.76 | +2.59 | 1.68x |
| PaintedBricks005 | 35.06 | 29.51 | color+roughness, normal XY+AO: 10x10 8x8 | +5.55 | 2.65x | 6 | 33.59 | +4.08 | 2.14x |
| Planks022 | 34.04 | 28.79 | color+roughness, normal XY+AO: 10x10 8x8 | +5.24 | 2.58x | 6 | 32.64 | +3.85 | 2.02x |
| PavingStones148 | 33.40 | 28.88 | color+roughness, normal XY+AO: 10x10 8x8 | +4.52 | 2.90x | 6 | 32.00 | +3.12 | 2.21x |
| PavingStones107 | 32.46 | 27.82 | color+AO, normal XY+roughness: 8x8 10x10 | +4.63 | 2.53x | 6 | 32.01 | +4.19 | 2.46x |
| Bricks016 | 39.91 | 34.71 | color+roughness, normal XY+AO: 10x10 8x8 | +5.21 | 2.90x | 6 | 37.06 | +2.36 | 1.68x |
| Rust008 | 39.23 | 35.61 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.61 | 2.45x | 6 | 38.24 | +2.62 | 2.35x |
| Asphalt026B | 33.47 | 27.27 | color+AO, normal XY+roughness: 10x10 8x8 | +6.20 | 2.84x | 6 | 33.27 | +6.00 | 2.86x |
| Tiles135B | 41.30 | 36.17 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +5.13 | 2.69x | 6 | 39.05 | +2.88 | 1.76x |
| WoodFloor024 | 44.24 | 41.51 | three textures, AO and roughness as L+A: 10x10 12x12 10x10 | +2.73 | 1.56x | 6 | 41.59 | +0.08 | 1.11x |
| Ground094B | 43.59 | 40.00 | color+roughness, normal XY+AO: 8x8 10x10 | +3.60 | 1.99x | 6 | 41.05 | +1.05 | 1.31x |
| Tiles108 | 48.63 | 42.37 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +6.26 | 3.73x | 6 | 46.09 | +3.72 | 2.46x |
| Fabric081A | 43.13 | 31.64 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +11.49 | >6.96x | 6 | 41.69 | +10.05 | >7.01x |
| WoodChips001 | 36.31 | 28.45 | color+roughness, normal XY+AO: 10x10 8x8 | +7.86 | 3.56x | 6 | 33.49 | +5.04 | 2.35x |
| PaintedBricks003 | 41.81 | 34.30 | color+AO, normal XY+roughness: 10x10 8x8 | +7.51 | 3.16x | 6 | 40.66 | +6.36 | 2.71x |
| Tiles114 | 42.25 | 35.18 | color+roughness, normal XY+AO: 10x10 8x8 | +7.07 | 3.11x | 6 | 39.59 | +4.41 | 2.00x |
| Rocks020 | 33.35 | 28.15 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +5.20 | 2.44x | 6 | 31.23 | +3.08 | 1.68x |
| DiamondPlate006A | 48.10 | 43.63 | color+AO, normal XY+roughness: 10x10 8x8 | +4.47 | 2.33x | 6 | 44.31 | +0.68 | 1.17x |
| Tiles136C | 40.16 | 36.89 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.27 | 2.20x | 6 | 37.94 | +1.04 | 1.31x |
| Tiles135C | 39.39 | 35.76 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.63 | 2.33x | 6 | 37.03 | +1.27 | 1.31x |

## Per material: v2 minus the headline recipe

| material | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 | color | normal | roughness | AO | seconds per run, v2 | headline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | +0.56 | -0.31 | +0.60 | -0.46 | +0.50 | +0.07 | +0.67 | +0.34 | +1.13 | +0.41 | 653 | 308 |
| PavingStones035 | +1.06 | +0.86 | +2.93 | +2.14 | +3.23 | +2.56 | +0.85 | +1.00 | +1.27 | +2.16 | 655 | 303 |
| Bricks113B | +1.58 | +1.62 | +0.90 | +0.37 | +1.31 | +0.79 | +1.62 | +1.69 | +1.36 | +1.66 | 656 | 316 |
| Rock061 | +2.71 | +2.76 | +1.23 | +0.85 | +1.06 | +0.10 | +1.70 | +3.29 | +2.73 | +2.39 | 652 | 315 |
| RoofingTiles011B | +3.00 | +3.18 | +1.50 | +1.94 | +2.06 | +2.25 | +2.34 | +3.29 | +2.79 | +3.55 | 653 | 401 |
| Snow010C | +1.19 | +1.06 | +0.96 | -0.41 | +1.53 | +0.89 | +1.58 | +1.24 | +0.91 | +2.34 | 653 | 322 |
| Tiles099 | +2.48 | +1.44 | +3.11 | +3.72 | +3.77 | +3.72 | +2.38 | +2.78 | +2.06 | +2.51 | 653 | 324 |
| PavingStones036 | +0.75 | +0.66 | +1.08 | +0.86 | +2.28 | +1.67 | +0.11 | +1.00 | +1.04 | +2.70 | 652 | 334 |
| PaintedMetal009 | +1.24 | +1.30 | +1.01 | +1.12 | +1.72 | +1.70 | +1.32 | +1.20 | +2.12 | +0.92 | 652 | 319 |
| Concrete044D | +0.49 | +0.20 | +0.32 | -0.34 | +0.58 | +0.00 | +0.41 | +0.72 | +0.23 | +0.59 | 652 | 364 |
| PavingStones020 | +2.37 | +2.21 | +1.69 | +1.83 | +2.09 | +1.51 | +1.97 | +2.63 | +1.87 | +3.88 | 652 | 367 |
| PaintedBricks005 | +1.47 | +1.31 | +0.88 | +1.14 | +1.59 | +1.66 | +1.73 | +1.54 | +0.90 | +1.60 | 652 | 290 |
| Planks022 | +1.40 | +1.17 | +1.68 | +2.50 | +2.62 | +3.08 | +1.47 | +1.41 | +0.93 | +2.77 | 652 | 322 |
| PavingStones148 | +1.40 | +1.45 | +0.85 | +0.42 | +1.53 | +0.63 | +1.00 | +1.86 | +0.82 | +1.53 | 652 | 313 |
| PavingStones107 | +0.44 | +0.14 | +1.12 | +1.22 | +2.48 | +2.58 | +0.34 | +0.53 | +0.15 | +0.96 | 651 | 319 |
| Bricks016 | +2.85 | +2.77 | +1.93 | +1.54 | +2.27 | +1.58 | +2.62 | +3.27 | +2.33 | +3.01 | 651 | 288 |
| Rust008 | +0.99 | +0.83 | +0.25 | -0.46 | +0.52 | -0.09 | +1.15 | +0.65 | +1.07 | +1.32 | 652 | 287 |
| Asphalt026B | +0.20 | -0.12 | +0.85 | -0.44 | +1.31 | -0.35 | -0.12 | +0.28 | +1.61 | +0.05 | 652 | 292 |
| Tiles135B | +2.25 | +2.19 | +1.89 | +2.11 | +2.80 | +3.01 | +2.13 | +1.94 | +2.59 | +3.02 | 652 | 292 |
| WoodFloor024 | +2.65 | +2.55 | +2.06 | +2.26 | +2.84 | +2.65 | +2.75 | +2.68 | +2.02 | +4.35 | 651 | 298 |
| Ground094B | +2.54 | +2.47 | +1.77 | +1.86 | +2.21 | +2.07 | +1.82 | +2.37 | +3.21 | +1.65 | 651 | 298 |
| Tiles108 | +2.54 | +1.89 | +3.79 | +4.10 | +3.42 | +4.56 | +1.73 | +3.04 | +2.04 | +2.30 | 651 | 298 |
| Fabric081A | +1.44 | -0.17 | +1.90 | +1.43 | +2.52 | +2.01 | +0.54 | +1.43 | +1.37 | +2.02 | 652 | 298 |
| WoodChips001 | +2.82 | +2.32 | +1.20 | +1.36 | +0.89 | +0.26 | +2.45 | +3.04 | +2.58 | +3.47 | 653 | 298 |
| PaintedBricks003 | +1.16 | +0.78 | +0.74 | -0.18 | +0.84 | +0.02 | +4.66 | +1.20 | +0.97 | +0.86 | 652 | 298 |
| Tiles114 | +2.65 | +1.86 | +3.13 | +2.99 | +3.75 | +3.26 | +2.33 | +2.64 | +3.06 | +2.95 | 652 | 298 |
| Rocks020 | +2.12 | +2.21 | +0.97 | +1.08 | +1.26 | +1.01 | +1.47 | +2.25 | +4.12 | +3.14 | 660 | 297 |
| DiamondPlate006A | +3.79 | +3.50 | +1.58 | +1.42 | +2.27 | +2.11 | +2.77 | +3.86 | +3.35 | +4.19 | 655 | 298 |
| Tiles136C | +2.23 | +2.45 | +1.63 | +1.99 | +2.36 | +2.70 | +2.43 | +2.12 | +2.22 | +2.28 | 656 | 298 |
| Tiles135C | +2.37 | +2.27 | +1.50 | +1.84 | +2.51 | +2.18 | +2.07 | +2.27 | +2.65 | +2.37 | 652 | 298 |

## RTXNTC, every rate: level 0 dB with the INT8 weights (with the FP8 weights)

| material | 1.67 asked, 1.81 bpp | 2.5 asked, 2.70 bpp | 3.75 asked, 4.03 bpp | 5 asked, 5.37 bpp | 6.67 asked, 7.13 bpp | 10 asked, 10.70 bpp | runs |
|---|---|---|---|---|---|---|---|
| Leather034D | 34.96 (34.90) | 36.41 (36.35) | 38.33 (38.29) | 39.92 (39.86) | 40.73 (40.57) | 44.68 (44.62) | i0049 to i0054 |
| PavingStones035 | 32.68 (32.55) | 33.79 (33.72) | 35.10 (34.98) | 36.23 (36.09) | 37.25 (37.11) | 39.97 (39.80) | i0055 to i0060 |
| Bricks113B | 32.98 (32.91) | 34.15 (34.05) | 35.59 (35.46) | 36.57 (36.46) | 37.81 (37.59) | 39.90 (39.88) | i0061 to i0066 |
| Rock061 | 35.10 (34.95) | 36.64 (36.51) | 38.19 (38.01) | 39.31 (39.12) | 40.65 (40.41) | 42.82 (42.66) | i0067 to i0072 |
| RoofingTiles011B | 38.34 (38.19) | 39.26 (39.09) | 40.85 (40.64) | 41.82 (41.62) | 42.64 (42.33) | 44.26 (43.89) | i0073 to i0078 |
| Snow010C | 32.61 (32.54) | 34.12 (34.02) | 36.19 (36.02) | 37.70 (37.47) | 39.04 (38.89) | 41.86 (41.84) | i0079 to i0084 |
| Tiles099 | 34.45 (34.31) | 38.93 (38.41) | 40.61 (40.09) | 41.64 (40.98) | 42.20 (41.94) | 45.32 (45.37) | i0085 to i0090 |
| PavingStones036 | 25.81 (25.75) | 26.91 (26.87) | 28.27 (28.17) | 29.53 (29.40) | 30.64 (30.45) | 32.98 (32.82) | i0091 to i0096 |
| PaintedMetal009 | 26.11 (26.03) | 27.58 (27.52) | 29.35 (29.30) | 30.85 (30.77) | 31.84 (31.69) | 35.23 (35.18) | i0097 to i0102 |
| Concrete044D | 32.85 (32.81) | 33.81 (33.77) | 35.17 (35.09) | 36.29 (36.15) | 37.32 (37.20) | 39.85 (39.72) | i0103 to i0108 |
| PavingStones020 | 35.18 (35.06) | 36.67 (36.57) | 38.17 (38.09) | 39.47 (39.31) | 40.72 (40.49) | 43.09 (42.98) | i0109 to i0114 |
| PaintedBricks005 | 29.53 (29.43) | 30.83 (30.78) | 32.80 (32.66) | 34.24 (34.06) | 35.29 (35.10) | 38.21 (38.12) | i0115 to i0120 |
| Planks022 | 28.38 (28.32) | 29.66 (29.55) | 31.48 (31.34) | 32.87 (32.73) | 33.93 (33.75) | 37.00 (36.90) | i0121 to i0126 |
| PavingStones148 | 28.80 (28.72) | 29.98 (29.90) | 31.44 (31.29) | 32.62 (32.48) | 33.86 (33.68) | 36.12 (36.15) | i0127 to i0132 |
| PavingStones107 | 27.21 (27.13) | 28.38 (28.32) | 29.88 (29.83) | 31.30 (31.21) | 32.32 (32.16) | 35.92 (35.93) | i0133 to i0138 |
| Bricks016 | 35.16 (34.99) | 36.71 (36.61) | 38.59 (38.38) | 39.76 (39.51) | 41.15 (40.83) | 43.34 (43.22) | i0139 to i0144 |
| Rust008 | 35.05 (35.00) | 36.16 (36.12) | 37.55 (37.49) | 38.74 (38.64) | 39.86 (39.72) | 42.17 (42.23) | i0145 to i0150 |
| Asphalt026B | 27.32 (27.28) | 28.76 (28.68) | 30.41 (30.35) | 32.04 (31.89) | 33.24 (33.10) | 37.17 (37.08) | i0151 to i0156 |
| Tiles135B | 37.05 (36.89) | 38.30 (38.13) | 40.28 (40.01) | 41.60 (41.27) | 42.80 (42.50) | 44.91 (44.72) | i0157 to i0162 |
| WoodFloor024 | 40.28 (40.17) | 41.93 (41.78) | 43.87 (43.81) | 45.25 (44.97) | 45.97 (45.65) | 47.98 (47.78) | i0163 to i0168 |
| Ground094B | 39.62 (39.54) | 40.91 (40.84) | 42.62 (42.38) | 43.92 (43.65) | 44.99 (44.73) | 47.19 (47.00) | i0169 to i0174 |
| Tiles108 | 44.55 (44.43) | 45.94 (45.77) | 47.41 (47.18) | 48.81 (48.46) | 48.88 (48.73) | 51.55 (51.25) | i0175 to i0180 |
| Fabric081A | 38.56 (38.50) | 41.33 (41.69) | 42.77 (42.76) | 43.25 (43.31) | 44.50 (44.29) | 47.10 (46.86) | i0181 to i0186 |
| WoodChips001 | 30.63 (30.39) | 32.73 (32.51) | 34.76 (34.57) | 35.94 (35.62) | 37.43 (37.10) | 40.20 (39.98) | i0187 to i0192 |
| PaintedBricks003 | 35.14 (35.05) | 36.84 (36.75) | 38.93 (38.82) | 40.80 (40.60) | 41.98 (41.75) | 46.14 (46.10) | i0193 to i0198 |
| Tiles114 | 40.77 (40.54) | 41.71 (41.50) | 42.75 (42.45) | 43.82 (43.46) | 44.91 (44.54) | 46.21 (45.70) | i0199 to i0204 |
| Rocks020 | 28.45 (28.30) | 29.78 (29.69) | 31.41 (31.24) | 32.50 (32.31) | 34.03 (33.79) | 36.49 (36.30) | i0205 to i0210 |
| DiamondPlate006A | 44.71 (44.42) | 46.48 (46.17) | 48.44 (48.11) | 49.55 (49.18) | 50.39 (49.83) | 51.89 (51.43) | i0211 to i0216 |
| Tiles136C | 36.46 (36.35) | 37.70 (37.54) | 39.33 (39.24) | 40.50 (40.35) | 41.66 (41.42) | 43.78 (43.53) | i0217 to i0222 |
| Tiles135C | 35.41 (35.29) | 36.73 (36.58) | 38.47 (38.25) | 39.81 (39.61) | 41.02 (40.72) | 43.17 (42.94) | i0223 to i0228 |

What is not equal between the methods: codec A has seed 0 and RTXNTC has one; RTXNTC's training is its default;
the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run.
