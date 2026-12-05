# codec A v2 on the 30 benchmark materials: v2 and the headline recipe, RTXNTC and ASTC -exhaustive, full mip chain, 2048

Materials: the 30 picks of `textures/bench30/selection.json`. Codec A: three seeds. This is NOT a clean test: the benchmark results of the headline recipe on these materials were known when v2 was designed. The settings of v2 were chosen on the eight development materials only, and no setting was changed after the first v2 run on these materials. The clean test is `results/figures/reserves_table.md`.

## The primary outcome

Codec A v2 minus RTXNTC (INT8 weights), level 0, at v2's chain memory, RTXNTC on a straight line between two rates.
**30 of 30 materials: median +1.12 dB, mean +0.99 dB, range -0.90 to +2.38 dB. v2 above on 25, RTXNTC above on 2, level (under 0.2 dB) on 3.**
Materials without the records of this comparison: none.

codec A v2: 4.597 chain bpp, seeds 0, 1, 2, batch 65536, trained on cuda:0, torch 2.15.0+cu132, scored from its files.
codec A, headline recipe: 4.565 chain bpp, seeds 0, 1, 2, batch 16384, trained on cuda:0, torch 2.15.0+cu132, scored from its files.
RTXNTC: LibNTC version: 0.10.1 HEAD-a8dca62 | Tools version:  main-8311b54, on NVIDIA GeForce RTX 4080, 100000 training steps, seed 1, six rates, our mip chain. Each .ntc file is scored two times through the same Vulkan path, with the INT8 and with the FP8 weights.
ASTC: astcenc -exhaustive, the best of all 540 block-size mixes of the five texture layouts.
All methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Rules: the docstring of `scripts/reserves_report.py`.

## Summary

| | materials | range | median | mean | wins |
|---|---|---|---|---|---|
| codec A v2 minus RTXNTC (INT8), level 0 at its own chain memory | 30 of 30 | -0.90 to +2.38 dB | +1.12 dB | +0.99 dB | above on 25, RTXNTC above on 2, level on 3; levels 0 to 5 above RTXNTC: 142 of 180 |
| RTXNTC (INT8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 30 of 30 | 0.75x to 1.61x | 1.27x | 1.27x | |
| codec A v2 minus RTXNTC (FP8), level 0 at its own chain memory | 30 of 30 | -0.57 to +2.48 dB | +1.28 dB | +1.17 dB | above on 26, RTXNTC above on 2, level on 2; levels 0 to 5 above RTXNTC: 149 of 180 |
| RTXNTC (FP8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 30 of 30 | 0.83x to 1.64x | 1.37x | 1.34x | |
| codec A v2 against ASTC: level 0 at equal chain memory | 30 of 30 | +2.23 to +11.49 dB | +4.92 dB | +5.26 dB | above ASTC on 30 of 30; levels 0 to 5 above ASTC, all seeds: 540 of 540 |
| ASTC memory for the level-0 quality of codec A v2 | 30 of 30 | 1.59x to 6.96x | 2.64x | 2.82x | 1 of the ratios are lower bounds |
| codec A, headline recipe minus RTXNTC (INT8), level 0 at its own chain memory | 30 of 30 | -4.59 to +2.22 dB | -0.83 dB | -0.84 dB | above on 9, RTXNTC above on 17, level on 4; levels 0 to 5 above RTXNTC: 98 of 180 |
| RTXNTC (INT8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 30 of 30 | 0.40x to 1.57x | 0.81x | 0.87x | |
| codec A, headline recipe minus RTXNTC (FP8), level 0 at its own chain memory | 30 of 30 | -4.25 to +2.32 dB | -0.72 dB | -0.67 dB | above on 11, RTXNTC above on 17, level on 2; levels 0 to 5 above RTXNTC: 102 of 180 |
| RTXNTC (FP8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 30 of 30 | 0.40x to 1.60x | 0.83x | 0.90x | |
| codec A, headline recipe against ASTC: level 0 at equal chain memory | 30 of 30 | -0.74 to +10.06 dB | +3.20 dB | +3.39 dB | above ASTC on 29 of 30; levels 0 to 5 above ASTC, all seeds: 536 of 540 |
| ASTC memory for the level-0 quality of codec A, headline recipe | 30 of 30 | 0.90x to 7.01x | 2.04x | 2.16x | 1 of the ratios are lower bounds |
| v2 minus the headline recipe, level 0 (v2 has 4.597 chain bpp, the headline 4.565) | 30 of 30 | +0.20 to +3.82 dB | +1.93 dB | +1.87 dB | |

codec A v2 minus RTXNTC (INT8) by mip level, median (mean), 30 materials: level 0 +1.12 (+0.99); level 1 +0.61 (+0.45); level 2 +1.35 (+1.83); level 3 +2.92 (+3.15); level 4 -2.00 (-1.20); level 5 +5.80 (+6.02).
codec A, headline recipe minus RTXNTC (INT8) by mip level, median (mean), 30 materials: level 0 -0.83 (-0.84); level 1 -1.16 (-1.16); level 2 +0.04 (+0.28); level 3 +1.45 (+1.75); level 4 -3.85 (-3.19); level 5 +4.06 (+4.31).
v2 minus the headline recipe by mip level, median (mean), 30 materials: level 0 +1.93 (+1.87); level 1 +1.62 (+1.63); level 2 +1.50 (+1.56); level 3 +1.56 (+1.43); level 4 +2.19 (+2.03); level 5 +1.83 (+1.75).
v2 minus the headline recipe by map at level 0, median (mean): color +1.71 (+1.71); normal +1.94 (+1.95); roughness +2.01 (+1.93); ao +2.54 (+2.29).
A memory ratio with > or with "at most" or "over" is a bound; the ranges, medians and means use the bound.

## Per material: codec A v2 (4.597 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of three seeds (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | Leather | 41.05 (c0083, c0113, c0143) | 0.05 | 39.00 | +2.05 | +2.10 | +2.05 +1.17 +1.41 +1.77 -0.46 +2.92 | 5 of 6 | 1.61x (7.42 bpp) | v2 |
| PavingStones035 | PavingStones | 36.49 (c0084, c0114, c0144) | 0.06 | 35.58 | +0.91 | +1.04 | +0.91 +0.63 +4.37 +3.09 +2.12 +8.21 | 6 of 6 | 1.27x (5.82 bpp) | v2 |
| Bricks113B | Bricks | 36.90 (c0085, c0115, c0145) | 0.09 | 36.00 | +0.90 | +1.02 | +0.90 +0.21 -0.09 +1.85 -5.09 +4.04 | 4 of 6 | 1.27x (5.84 bpp) | v2 |
| Rock061 | Rock | 40.09 (c0086, c0116, c0146) | 0.05 | 38.67 | +1.42 | +1.61 | +1.42 +0.34 +0.18 +2.44 -5.58 +2.67 | 5 of 6 | 1.39x (6.39 bpp) | v2 |
| RoofingTiles011B | RoofingTiles | 41.26 (c0087, c0117, c0147) | 0.11 | 41.26 | -0.00 | +0.21 | -0.00 -1.22 -0.26 +2.44 -4.31 +6.19 | 2 of 6 | 1.00x (4.59 bpp) | level |
| Snow010C | Snow | 38.00 (c0088, c0118, c0148) | 0.09 | 36.83 | +1.17 | +1.37 | +1.17 +1.89 +3.18 +3.56 -0.99 +8.60 | 5 of 6 | 1.25x (5.76 bpp) | v2 |
| Tiles099 | Tiles | 41.44 (c0089, c0119, c0149) | 0.12 | 41.04 | +0.39 | +0.97 | +0.39 +0.27 +5.06 +8.67 +9.71 +13.44 | 6 of 6 | 1.11x (5.10 bpp) | v2 |
| PavingStones036 | PavingStones | 30.48 (c0090, c0120, c0150) | 0.04 | 28.81 | +1.67 | +1.79 | +1.67 +1.28 +1.99 +3.42 -0.54 +8.47 | 5 of 6 | 1.50x (6.87 bpp) | v2 |
| PaintedMetal009 | PaintedMetal | 31.88 (c0091, c0121, c0151) | 0.03 | 29.98 | +1.90 | +1.96 | +1.90 +1.49 +1.22 +3.00 -1.16 +5.96 | 5 of 6 | 1.56x (7.17 bpp) | v2 |
| Concrete044D | Concrete | 36.83 (c0092, c0122, c0152) | 0.04 | 35.64 | +1.19 | +1.29 | +1.19 +0.87 +1.39 +0.90 -3.83 +1.83 | 5 of 6 | 1.37x (6.30 bpp) | v2 |
| PavingStones020 | PavingStones | 40.14 (c0093, c0123, c0153) | 0.01 | 38.71 | +1.42 | +1.53 | +1.42 +0.03 +1.30 +3.55 -3.49 +4.71 | 5 of 6 | 1.37x (6.31 bpp) | v2 |
| PaintedBricks005 | PaintedBricks | 35.08 (c0094, c0124, c0154) | 0.04 | 33.41 | +1.67 | +1.83 | +1.67 +1.12 +1.25 +2.48 -2.62 +4.43 | 5 of 6 | 1.47x (6.77 bpp) | v2 |
| Planks022 | Planks | 34.02 (c0095, c0125, c0155) | 0.05 | 32.06 | +1.95 | +2.09 | +1.95 +1.46 +4.28 +3.27 +1.36 +9.18 | 6 of 6 | 1.57x (7.23 bpp) | v2 |
| PavingStones148 | PavingStones | 33.42 (c0096, c0126, c0156) | 0.02 | 31.94 | +1.48 | +1.63 | +1.48 +0.82 +0.74 +1.94 -4.42 +4.76 | 5 of 6 | 1.41x (6.49 bpp) | v2 |
| PavingStones107 | PavingStones | 32.46 (c0097, c0127, c0157) | 0.03 | 30.48 | +1.98 | +2.04 | +1.98 +1.44 +3.94 +2.35 +1.07 +6.71 | 6 of 6 | 1.58x (7.27 bpp) | v2 |
| Bricks016 | Bricks | 39.89 (c0098, c0128, c0158) | 0.05 | 39.08 | +0.81 | +1.03 | +0.81 -0.35 +0.50 +3.98 -1.81 +6.64 | 4 of 6 | 1.20x (5.53 bpp) | v2 |
| Rust008 | Rust | 39.25 (c0099, c0129, c0159) | 0.04 | 38.05 | +1.19 | +1.27 | +1.19 +0.65 +0.13 +2.30 -3.28 +4.28 | 5 of 6 | 1.34x (6.16 bpp) | v2 |
| Asphalt026B | Asphalt | 33.48 (c0100, c0130, c0160) | 0.04 | 31.10 | +2.38 | +2.48 | +2.38 +1.47 +2.54 +0.55 +0.97 +5.52 | 6 of 6 | 1.60x (7.35 bpp) | v2 |
| Tiles135B | Tiles | 41.38 (c0101, c0131, c0161) | 0.20 | 40.84 | +0.55 | +0.84 | +0.55 +0.04 +1.68 +2.83 -0.64 +7.12 | 5 of 6 | 1.12x (5.15 bpp) | v2 |
| WoodFloor024 | WoodFloor | 44.26 (c0102, c0132, c0162) | 0.14 | 44.45 | -0.19 | -0.04 | -0.19 -0.28 +2.34 +3.02 -0.37 +5.65 | 3 of 6 | 0.96x (4.41 bpp) | level |
| Ground094B | Ground | 43.64 (c0103, c0133, c0163) | 0.08 | 43.17 | +0.47 | +0.72 | +0.47 +0.05 +1.31 +3.13 -3.04 +8.73 | 5 of 6 | 1.11x (5.08 bpp) | v2 |
| Tiles108 | Tiles | 48.61 (c0104, c0134, c0164) | 0.57 | 48.00 | +0.61 | +0.89 | +0.61 +0.99 +6.35 +7.47 +5.80 +10.60 | 6 of 6 | 1.13x (5.18 bpp) | v2 |
| Fabric081A | Fabric | 43.13 (c0105, c0135, c0165) | 0.00 | 42.98 | +0.15 | +0.14 | +0.15 +0.77 +4.44 +4.84 +5.23 +6.33 | 6 of 6 | 1.09x (5.02 bpp) | level |
| WoodChips001 | WoodChips | 36.33 (c0106, c0136, c0166) | 0.04 | 35.26 | +1.07 | +1.32 | +1.07 +0.01 -0.17 +5.44 -2.19 +3.05 | 4 of 6 | 1.27x (5.83 bpp) | v2 |
| PaintedBricks003 | PaintedBricks | 41.82 (c0107, c0137, c0167) | 0.03 | 39.72 | +2.10 | +2.25 | +2.10 +1.33 +2.55 +1.10 -3.58 +2.50 | 5 of 6 | 1.50x (6.89 bpp) | v2 |
| Tiles114 | Tiles | 42.31 (c0108, c0138, c0168) | 0.12 | 43.20 | -0.90 | -0.57 | -0.90 -1.75 +1.64 +4.48 -0.41 +8.27 | 3 of 6 | 0.75x (3.46 bpp) | RTXNTC |
| Rocks020 | Rocks | 33.37 (c0109, c0139, c0169) | 0.07 | 31.87 | +1.50 | +1.68 | +1.50 +0.59 +0.18 +2.37 -5.34 +4.69 | 5 of 6 | 1.39x (6.37 bpp) | v2 |
| DiamondPlate006A | DiamondPlate | 48.11 (c0110, c0140, c0170) | 0.03 | 48.91 | -0.80 | -0.45 | -0.80 -1.49 -0.76 +4.26 -2.97 +3.45 | 2 of 6 | 0.83x (3.81 bpp) | RTXNTC |
| Tiles136C | Tiles | 40.19 (c0111, c0141, c0171) | 0.10 | 39.82 | +0.37 | +0.48 | +0.37 -0.19 +1.13 +2.17 -3.07 +6.45 | 4 of 6 | 1.09x (5.02 bpp) | v2 |
| Tiles135C | Tiles | 39.37 (c0112, c0142, c0172) | 0.09 | 39.03 | +0.34 | +0.55 | +0.34 -0.16 +1.08 +1.86 -3.11 +5.23 | 4 of 6 | 1.07x (4.94 bpp) | v2 |

## Per material: codec A, headline recipe (4.565 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of three seeds (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | Leather | 40.47 (r1774, r1775, r1776) | 0.05 | 38.96 | +1.51 | +1.56 | +1.51 +1.06 +0.80 +2.06 -0.95 +2.78 | 5 of 6 | 1.44x (6.56 bpp) | headline |
| PavingStones035 | PavingStones | 35.40 (r1777, r1778, r1779) | 0.02 | 35.55 | -0.15 | -0.02 | -0.15 -0.23 +1.41 +0.89 -0.99 +5.83 | 3 of 6 | 0.96x (4.39 bpp) | level |
| Bricks113B | Bricks | 35.26 (r1786, r1787, r1788) | 0.02 | 35.98 | -0.72 | -0.60 | -0.72 -1.51 -0.93 +1.42 -6.42 +3.21 | 2 of 6 | 0.82x (3.73 bpp) | RTXNTC |
| Rock061 | Rock | 37.35 (r1795, r1796, r1797) | 0.02 | 38.64 | -1.29 | -1.10 | -1.29 -2.46 -0.98 +1.66 -6.55 +2.59 | 2 of 6 | 0.73x (3.32 bpp) | RTXNTC |
| RoofingTiles011B | RoofingTiles | 38.28 (r1804, r1805, r1806) | 0.07 | 41.24 | -2.95 | -2.74 | -2.95 -4.41 -1.89 +0.42 -6.49 +3.98 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Snow010C | Snow | 36.79 (r1813, r1814, r1815) | 0.04 | 36.79 | -0.00 | +0.19 | -0.00 +0.76 +2.33 +3.86 -2.42 +7.64 | 4 of 6 | 1.00x (4.56 bpp) | level |
| Tiles099 | Tiles | 39.03 (r1822, r1823, r1824) | 0.22 | 41.02 | -1.99 | -1.42 | -1.99 -1.21 +1.92 +4.89 +6.05 +9.77 | 4 of 6 | 0.61x (2.78 bpp) | RTXNTC |
| PavingStones036 | PavingStones | 29.65 (r1831, r1832, r1833) | 0.10 | 28.78 | +0.87 | +0.99 | +0.87 +0.60 +0.85 +2.44 -2.77 +6.69 | 5 of 6 | 1.22x (5.55 bpp) | headline |
| PaintedMetal009 | PaintedMetal | 30.62 (r1840, r1841, r1842) | 0.04 | 29.95 | +0.68 | +0.74 | +0.68 +0.32 +0.20 +2.09 -2.84 +4.22 | 5 of 6 | 1.13x (5.17 bpp) | headline |
| Concrete044D | Concrete | 36.33 (r1849, r1850, r1851) | 0.02 | 35.62 | +0.71 | +0.81 | +0.71 +0.65 +0.98 +1.14 -4.34 +1.65 | 5 of 6 | 1.19x (5.43 bpp) | headline |
| PavingStones020 | PavingStones | 37.74 (r1858, r1859, r1860) | 0.05 | 38.68 | -0.95 | -0.84 | -0.95 -2.14 -0.47 +1.64 -5.58 +3.13 | 2 of 6 | 0.80x (3.65 bpp) | RTXNTC |
| PaintedBricks005 | PaintedBricks | 33.57 (r1867, r1868, r1869) | 0.03 | 33.37 | +0.20 | +0.35 | +0.20 -0.33 +0.20 +1.25 -4.65 +2.64 | 4 of 6 | 1.04x (4.75 bpp) | level |
| Planks022 | Planks | 32.58 (r1876, r1877, r1878) | 0.09 | 32.03 | +0.55 | +0.69 | +0.55 +0.23 +2.46 +0.73 -1.20 +6.18 | 5 of 6 | 1.12x (5.09 bpp) | headline |
| PavingStones148 | PavingStones | 32.01 (r1885, r1886, r1887) | 0.02 | 31.91 | +0.10 | +0.25 | +0.10 -0.57 -0.11 +1.59 -5.81 +4.10 | 3 of 6 | 1.02x (4.68 bpp) | level |
| PavingStones107 | PavingStones | 32.00 (r1894, r1895, r1896) | 0.04 | 30.45 | +1.56 | +1.62 | +1.56 +1.27 +2.86 +1.05 -1.40 +4.02 | 5 of 6 | 1.44x (6.59 bpp) | headline |
| Bricks016 | Bricks | 37.03 (r1903, r1904, r1905) | 0.09 | 39.05 | -2.02 | -1.79 | -2.02 -3.12 -1.33 +2.20 -3.95 +4.93 | 2 of 6 | 0.64x (2.93 bpp) | RTXNTC |
| Rust008 | Rust | 38.28 (r1912, r1913, r1914) | 0.06 | 38.02 | +0.25 | +0.33 | +0.25 -0.28 -0.19 +2.69 -3.74 +4.34 | 3 of 6 | 1.06x (4.84 bpp) | headline |
| Asphalt026B | Asphalt | 33.28 (r1921, r1922, r1923) | 0.03 | 31.06 | +2.22 | +2.32 | +2.22 +1.92 +1.86 +1.47 -0.07 +6.09 | 5 of 6 | 1.57x (7.17 bpp) | headline |
| Tiles135B | Tiles | 39.01 (r1930, r1931, r1932) | 0.10 | 40.81 | -1.80 | -1.51 | -1.80 -2.23 -0.38 +0.75 -3.66 +4.21 | 2 of 6 | 0.70x (3.18 bpp) | RTXNTC |
| WoodFloor024 | WoodFloor | 41.59 (r1939, r1940, r1941) | 0.25 | 44.42 | -2.83 | -2.68 | -2.83 -2.84 +0.19 +0.54 -3.11 +2.92 | 3 of 6 | 0.55x (2.52 bpp) | RTXNTC |
| Ground094B | Ground | 41.03 (r1948, r1949, r1950) | 0.06 | 43.14 | -2.11 | -1.86 | -2.11 -2.46 -0.45 +1.28 -5.37 +6.58 | 2 of 6 | 0.61x (2.79 bpp) | RTXNTC |
| Tiles108 | Tiles | 45.98 (r1957, r1958, r1959) | 0.32 | 47.97 | -1.99 | -1.71 | -1.99 -1.12 +2.48 +3.21 +2.54 +6.03 | 4 of 6 | 0.60x (2.73 bpp) | RTXNTC |
| Fabric081A | Fabric | 41.70 (r1966, r1967, r1968) | 0.13 | 42.96 | -1.26 | -1.27 | -1.26 +0.92 +2.26 +3.10 +2.45 +4.14 | 5 of 6 | 0.67x (3.04 bpp) | RTXNTC |
| WoodChips001 | WoodChips | 33.43 (r1975, r1976, r1977) | 0.12 | 35.23 | -1.79 | -1.55 | -1.79 -2.41 -1.55 +3.90 -3.25 +2.87 | 2 of 6 | 0.69x (3.17 bpp) | RTXNTC |
| PaintedBricks003 | PaintedBricks | 40.59 (r1984, r1985, r1986) | 0.11 | 39.68 | +0.91 | +1.06 | +0.91 +0.60 +1.74 +0.85 -4.28 +2.18 | 5 of 6 | 1.14x (5.22 bpp) | headline |
| Tiles114 | Tiles | 39.44 (r1993, r1994, r1995) | 0.27 | 43.18 | -3.73 | -3.40 | -3.73 -3.94 -1.56 +1.21 -4.11 +4.69 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Rocks020 | Rocks | 31.16 (r2002, r2003, r2004) | 0.13 | 31.85 | -0.69 | -0.50 | -0.69 -1.70 -0.88 +1.35 -6.61 +3.90 | 2 of 6 | 0.84x (3.83 bpp) | RTXNTC |
| DiamondPlate006A | DiamondPlate | 44.29 (r2011, r2012, r2013) | 0.05 | 48.88 | -4.59 | -4.25 | -4.59 -4.90 -2.31 +2.77 -5.17 +1.38 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Tiles136C | Tiles | 37.86 (r2020, r2021, r2022) | 0.17 | 39.80 | -1.93 | -1.82 | -1.93 -2.65 -0.44 +0.23 -5.47 +3.80 | 2 of 6 | 0.62x (2.83 bpp) | RTXNTC |
| Tiles135C | Tiles | 36.94 (r2029, r2030, r2031) | 0.17 | 39.00 | -2.06 | -1.85 | -2.06 -2.46 -0.54 -0.05 -5.60 +2.82 | 1 of 6 | 0.63x (2.86 bpp) | RTXNTC |

## Per material: against ASTC -exhaustive, the best of five layouts

| material | v2 level 0 | ASTC level 0 at v2's chain memory | that ASTC mix | v2 over ASTC | ASTC memory for v2's quality | levels 0 to 5 above ASTC, per seed | headline level 0 | headline over ASTC | ASTC memory for the headline's quality |
|---|---|---|---|---|---|---|---|---|---|
| Leather034D | 41.05 | 34.05 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +7.00 | 3.62x | 6, 6, 6 | 40.47 | +6.42 | 3.51x |
| PavingStones035 | 36.49 | 31.70 | color+AO, normal XY+roughness: 10x10 8x8 | +4.78 | 2.90x | 6, 6, 6 | 35.40 | +3.70 | 2.46x |
| Bricks113B | 36.90 | 33.92 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.98 | 2.36x | 6, 6, 6 | 35.26 | +1.34 | 1.54x |
| Rock061 | 40.09 | 35.22 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +4.87 | 2.79x | 6, 6, 6 | 37.35 | +2.14 | 1.68x |
| RoofingTiles011B | 41.26 | 39.03 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.23 | 1.88x | 6, 6, 6 | 38.28 | -0.74 | 0.90x |
| Snow010C | 38.00 | 33.52 | color+roughness, normal XY+AO: 8x8 10x10 | +4.48 | 2.07x | 6, 6, 6 | 36.79 | +3.27 | 1.88x |
| Tiles099 | 41.44 | 32.11 | color+AO, normal XY+roughness: 8x8 10x10 | +9.33 | 3.16x | 6, 6, 6 | 39.03 | +6.92 | 2.18x |
| PavingStones036 | 30.48 | 26.14 | color+AO, normal XY+roughness: 10x10 8x8 | +4.34 | 2.44x | 6, 6, 6 | 29.65 | +3.51 | 2.21x |
| PaintedMetal009 | 31.88 | 25.83 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +6.05 | 3.48x | 6, 6, 6 | 30.62 | +4.80 | 2.92x |
| Concrete044D | 36.83 | 33.53 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.30 | 2.33x | 6, 6, 6 | 36.33 | +2.80 | 2.21x |
| PavingStones020 | 40.14 | 35.17 | color+roughness, normal XY+AO: 10x10 8x8 | +4.97 | 2.44x | 6, 6, 6 | 37.74 | +2.57 | 1.64x |
| PaintedBricks005 | 35.08 | 29.51 | color+roughness, normal XY+AO: 10x10 8x8 | +5.57 | 2.69x | 6, 6, 6 | 33.57 | +4.06 | 2.06x |
| Planks022 | 34.02 | 28.79 | color+roughness, normal XY+AO: 10x10 8x8 | +5.23 | 2.58x | 6, 6, 6 | 32.58 | +3.79 | 2.02x |
| PavingStones148 | 33.42 | 28.88 | color+roughness, normal XY+AO: 10x10 8x8 | +4.53 | 2.90x | 6, 6, 6 | 32.01 | +3.12 | 2.21x |
| PavingStones107 | 32.46 | 27.82 | color+AO, normal XY+roughness: 8x8 10x10 | +4.63 | 2.53x | 6, 6, 6 | 32.00 | +4.18 | 2.46x |
| Bricks016 | 39.89 | 34.71 | color+roughness, normal XY+AO: 10x10 8x8 | +5.18 | 2.90x | 6, 6, 6 | 37.03 | +2.32 | 1.66x |
| Rust008 | 39.25 | 35.61 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.63 | 2.45x | 6, 6, 6 | 38.28 | +2.66 | 2.35x |
| Asphalt026B | 33.48 | 27.27 | color+AO, normal XY+roughness: 10x10 8x8 | +6.21 | 2.84x | 6, 6, 6 | 33.28 | +6.01 | 2.86x |
| Tiles135B | 41.38 | 36.17 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +5.21 | 2.69x | 6, 6, 6 | 39.01 | +2.84 | 1.76x |
| WoodFloor024 | 44.26 | 41.51 | three textures, AO and roughness as L+A: 10x10 12x12 10x10 | +2.75 | 1.59x | 6, 6, 6 | 41.59 | +0.08 | 1.08x |
| Ground094B | 43.64 | 40.00 | color+roughness, normal XY+AO: 8x8 10x10 | +3.64 | 2.13x | 6, 6, 6 | 41.03 | +1.03 | 1.31x |
| Tiles108 | 48.61 | 42.37 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +6.24 | 3.65x | 6, 6, 6 | 45.98 | +3.61 | 2.39x |
| Fabric081A | 43.13 | 31.64 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +11.49 | >6.96x | 6, 6, 6 | 41.70 | +10.06 | >7.01x |
| WoodChips001 | 36.33 | 28.45 | color+roughness, normal XY+AO: 10x10 8x8 | +7.88 | 3.67x | 6, 6, 6 | 33.43 | +4.99 | 2.35x |
| PaintedBricks003 | 41.82 | 34.30 | color+AO, normal XY+roughness: 10x10 8x8 | +7.52 | 3.16x | 6, 6, 6 | 40.59 | +6.29 | 2.71x |
| Tiles114 | 42.31 | 35.18 | color+roughness, normal XY+AO: 10x10 8x8 | +7.13 | 3.11x | 6, 6, 6 | 39.44 | +4.27 | 2.00x |
| Rocks020 | 33.37 | 28.15 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +5.22 | 2.44x | 6, 6, 6 | 31.16 | +3.01 | 1.68x |
| DiamondPlate006A | 48.11 | 43.63 | color+AO, normal XY+roughness: 10x10 8x8 | +4.48 | 2.33x | 6, 6, 6 | 44.29 | +0.66 | 1.17x |
| Tiles136C | 40.19 | 36.89 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.30 | 2.13x | 6, 6, 6 | 37.86 | +0.97 | 1.31x |
| Tiles135C | 39.37 | 35.76 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.61 | 2.24x | 6, 6, 6 | 36.94 | +1.18 | 1.31x |

## Per material: v2 minus the headline recipe

| material | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 | color | normal | roughness | AO | seconds per run, v2 | headline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | +0.58 | +0.13 | +0.62 | -0.24 | +0.53 | +0.16 | +0.75 | +0.40 | +1.15 | +0.28 | 653 | 309 |
| PavingStones035 | +1.09 | +0.88 | +2.98 | +2.23 | +3.14 | +2.47 | +0.90 | +1.01 | +1.32 | +2.20 | 655 | 314 |
| Bricks113B | +1.64 | +1.74 | +0.86 | +0.46 | +1.36 | +0.87 | +1.68 | +1.83 | +1.36 | +1.68 | 656 | 316 |
| Rock061 | +2.73 | +2.82 | +1.17 | +0.82 | +1.00 | +0.12 | +1.67 | +3.31 | +2.78 | +2.56 | 652 | 315 |
| RoofingTiles011B | +2.97 | +3.21 | +1.64 | +2.06 | +2.20 | +2.25 | +2.35 | +3.21 | +2.83 | +3.45 | 653 | 345 |
| Snow010C | +1.21 | +1.16 | +0.87 | -0.26 | +1.47 | +1.00 | +1.48 | +1.26 | +0.98 | +2.34 | 653 | 323 |
| Tiles099 | +2.41 | +1.50 | +3.16 | +3.81 | +3.77 | +3.81 | +2.24 | +2.84 | +2.13 | +2.62 | 653 | 332 |
| PavingStones036 | +0.83 | +0.70 | +1.15 | +1.01 | +2.27 | +1.82 | +0.25 | +1.05 | +1.02 | +2.80 | 652 | 334 |
| PaintedMetal009 | +1.26 | +1.21 | +1.04 | +0.94 | +1.70 | +1.76 | +1.42 | +1.15 | +2.19 | +0.99 | 659 | 319 |
| Concrete044D | +0.51 | +0.24 | +0.41 | -0.20 | +0.56 | +0.22 | +0.40 | +0.74 | +0.28 | +0.50 | 655 | 365 |
| PavingStones020 | +2.40 | +2.20 | +1.79 | +1.96 | +2.13 | +1.63 | +1.90 | +2.68 | +1.91 | +3.88 | 658 | 366 |
| PaintedBricks005 | +1.51 | +1.48 | +1.06 | +1.28 | +2.07 | +1.84 | +1.79 | +1.57 | +0.95 | +1.61 | 654 | 288 |
| Planks022 | +1.44 | +1.24 | +1.83 | +2.57 | +2.58 | +3.10 | +1.52 | +1.43 | +1.00 | +2.96 | 656 | 322 |
| PavingStones148 | +1.41 | +1.41 | +0.87 | +0.39 | +1.43 | +0.72 | +1.09 | +1.83 | +0.86 | +1.47 | 652 | 313 |
| PavingStones107 | +0.45 | +0.20 | +1.09 | +1.33 | +2.49 | +2.72 | +0.42 | +0.46 | +0.25 | +1.04 | 651 | 313 |
| Bricks016 | +2.85 | +2.80 | +1.87 | +1.83 | +2.18 | +1.72 | +2.51 | +3.27 | +2.57 | +2.84 | 651 | 288 |
| Rust008 | +0.97 | +0.95 | +0.32 | -0.35 | +0.50 | -0.02 | +1.14 | +0.67 | +0.99 | +1.27 | 652 | 288 |
| Asphalt026B | +0.20 | -0.42 | +0.70 | -0.88 | +1.07 | -0.53 | -0.17 | +0.30 | +1.73 | +0.01 | 652 | 292 |
| Tiles135B | +2.38 | +2.29 | +2.09 | +2.12 | +3.05 | +2.95 | +2.32 | +2.05 | +2.75 | +2.69 | 652 | 291 |
| WoodFloor024 | +2.67 | +2.59 | +2.17 | +2.52 | +2.76 | +2.77 | +2.74 | +2.64 | +2.25 | +4.19 | 651 | 298 |
| Ground094B | +2.61 | +2.54 | +1.77 | +1.88 | +2.36 | +2.19 | +1.74 | +2.47 | +3.33 | +1.72 | 651 | 298 |
| Tiles108 | +2.64 | +2.13 | +3.87 | +4.26 | +3.29 | +4.54 | +1.90 | +3.10 | +2.11 | +2.96 | 651 | 298 |
| Fabric081A | +1.43 | -0.14 | +2.18 | +1.75 | +2.75 | +2.19 | +0.54 | +1.47 | +1.37 | +1.93 | 652 | 298 |
| WoodChips001 | +2.90 | +2.45 | +1.41 | +1.58 | +1.10 | +0.22 | +2.54 | +3.08 | +2.64 | +3.75 | 658 | 299 |
| PaintedBricks003 | +1.23 | +0.76 | +0.83 | +0.29 | +0.74 | +0.37 | +4.34 | +1.26 | +1.23 | +0.84 | 661 | 298 |
| Tiles114 | +2.86 | +2.21 | +3.22 | +3.31 | +3.74 | +3.62 | +2.54 | +2.82 | +3.27 | +3.33 | 660 | 298 |
| Rocks020 | +2.21 | +2.31 | +1.07 | +1.07 | +1.32 | +0.84 | +1.56 | +2.33 | +4.18 | +3.34 | 665 | 298 |
| DiamondPlate006A | +3.82 | +3.43 | +1.59 | +1.53 | +2.25 | +2.12 | +2.93 | +3.87 | +3.39 | +4.25 | 671 | 298 |
| Tiles136C | +2.33 | +2.49 | +1.59 | +1.98 | +2.43 | +2.67 | +2.52 | +2.21 | +2.32 | +2.63 | 668 | 298 |
| Tiles135C | +2.44 | +2.33 | +1.65 | +1.95 | +2.53 | +2.45 | +2.21 | +2.28 | +2.73 | +2.51 | 669 | 298 |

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

What is not equal between the methods: codec A has three seeds and RTXNTC has one; RTXNTC's training is its default;
the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run.
