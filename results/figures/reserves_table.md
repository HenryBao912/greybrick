# The test on the reserve materials: codec A v2 and the headline recipe, RTXNTC and ASTC -exhaustive, full mip chain, 2048

Materials: the 14 reserves of `textures/bench30/selection.json` that passed the download check, of 14 reserves. Dropped: none. No method compressed these materials before this test, and no setting was changed after the first run on them.

## The primary outcome

Codec A v2 minus RTXNTC (INT8 weights), level 0, at v2's chain memory, RTXNTC on a straight line between two rates.
**14 of 14 materials: median +1.28 dB, mean +1.10 dB, range +0.15 to +1.81 dB. v2 above on 13, RTXNTC above on 0, level (under 0.2 dB) on 1.**
Materials without the records of this comparison: none.

codec A v2: 4.597 chain bpp, seeds 0, 1, 2, batch 65536, trained on cuda:0, torch 2.15.0+cu132, scored from its files.
codec A, headline recipe: 4.565 chain bpp, seeds 0, 1, 2, batch 16384, trained on mps:0, torch 2.15.0, scored from its files.
RTXNTC: LibNTC version: 0.10.1 HEAD-a8dca62 | Tools version:  main-8311b54, on NVIDIA GeForce RTX 4080, 100000 training steps, seed 1, six rates, our mip chain. Each .ntc file is scored two times through the same Vulkan path, with the INT8 and with the FP8 weights.
ASTC: astcenc -exhaustive, the best of all 540 block-size mixes of the five texture layouts.
All methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Rules: the docstring of `scripts/reserves_report.py`.

## Summary

| | materials | range | median | mean | wins |
|---|---|---|---|---|---|
| codec A v2 minus RTXNTC (INT8), level 0 at its own chain memory | 14 of 14 | +0.15 to +1.81 dB | +1.28 dB | +1.10 dB | above on 13, RTXNTC above on 0, level on 1; levels 0 to 5 above RTXNTC: 69 of 84 |
| RTXNTC (INT8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 14 of 14 | 1.04x to 1.76x | 1.27x | 1.32x | |
| codec A v2 minus RTXNTC (FP8), level 0 at its own chain memory | 14 of 14 | +0.34 to +1.91 dB | +1.41 dB | +1.27 dB | above on 14, RTXNTC above on 0, level on 0; levels 0 to 5 above RTXNTC: 71 of 84 |
| RTXNTC (FP8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 14 of 14 | 1.09x to 1.78x | 1.34x | 1.37x | |
| codec A v2 against ASTC: level 0 at equal chain memory | 14 of 14 | +3.83 to +6.11 dB | +4.97 dB | +4.91 dB | above ASTC on 14 of 14; levels 0 to 5 above ASTC, all seeds: 252 of 252 |
| ASTC memory for the level-0 quality of codec A v2 | 14 of 14 | 2.07x to 3.62x | 2.65x | 2.65x |  |
| codec A, headline recipe minus RTXNTC (INT8), level 0 at its own chain memory | 14 of 14 | -1.94 to +1.57 dB | -0.04 dB | -0.19 dB | above on 6, RTXNTC above on 6, level on 2; levels 0 to 5 above RTXNTC: 48 of 84 |
| RTXNTC (INT8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 14 of 14 | 0.58x to 1.35x | 0.99x | 0.98x | |
| codec A, headline recipe minus RTXNTC (FP8), level 0 at its own chain memory | 14 of 14 | -1.75 to +1.67 dB | +0.10 dB | -0.02 dB | above on 6, RTXNTC above on 6, level on 2; levels 0 to 5 above RTXNTC: 51 of 84 |
| RTXNTC (FP8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 14 of 14 | 0.61x to 1.38x | 1.02x | 1.01x | |
| codec A, headline recipe against ASTC: level 0 at equal chain memory | 14 of 14 | +1.81 to +4.57 dB | +3.74 dB | +3.59 dB | above ASTC on 14 of 14; levels 0 to 5 above ASTC, all seeds: 252 of 252 |
| ASTC memory for the level-0 quality of codec A, headline recipe | 14 of 14 | 1.56x to 2.81x | 2.21x | 2.16x |  |
| v2 minus the headline recipe, level 0 (v2 has 4.597 chain bpp, the headline 4.565) | 14 of 14 | +0.25 to +2.27 dB | +1.47 dB | +1.32 dB | |

codec A v2 minus RTXNTC (INT8) by mip level, median (mean), 14 materials: level 0 +1.28 (+1.10); level 1 +0.42 (+0.55); level 2 +1.94 (+1.50); level 3 +2.32 (+2.22); level 4 -1.81 (-1.89); level 5 +3.81 (+3.86).
codec A, headline recipe minus RTXNTC (INT8) by mip level, median (mean), 14 materials: level 0 -0.04 (-0.19); level 1 -0.44 (-0.51); level 2 +0.13 (+0.14); level 3 +0.99 (+1.39); level 4 -3.98 (-3.71); level 5 +2.70 (+2.62).
v2 minus the headline recipe by mip level, median (mean), 14 materials: level 0 +1.47 (+1.32); level 1 +1.20 (+1.09); level 2 +1.37 (+1.38); level 3 +0.87 (+0.87); level 4 +1.81 (+1.85); level 5 +1.35 (+1.28).
v2 minus the headline recipe by map at level 0, median (mean): color +1.43 (+1.31); normal +1.39 (+1.31); roughness +1.37 (+1.60); ao +1.58 (+1.71).
A memory ratio with > or with "at most" or "over" is a bound; the ranges, medians and means use the bound.

## Per material: codec A v2 (4.597 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of three seeds (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| Rock043S | Rock | 31.87 (c0041, c0042, c0043) | 0.05 | 30.70 | +1.18 | +1.31 | +1.18 +0.12 +1.42 +1.22 -4.93 +2.51 | 5 of 6 | 1.23x (5.63 bpp) | v2 |
| Ground042 | Ground | 27.52 (c0044, c0045, c0046) | 0.04 | 25.74 | +1.78 | +1.88 | +1.78 +0.82 +0.83 +0.32 -1.52 +2.61 | 5 of 6 | 1.40x (6.42 bpp) | v2 |
| Bricks043 | Bricks | 32.88 (c0047, c0048, c0049) | 0.03 | 31.07 | +1.81 | +1.91 | +1.81 +1.60 +1.33 +1.82 -2.11 +6.12 | 5 of 6 | 1.56x (7.19 bpp) | v2 |
| CorrugatedSteel008C | CorrugatedSteel | 38.70 (c0050, c0051, c0052) | 0.07 | 38.55 | +0.15 | +0.34 | +0.15 -0.36 +1.85 +3.54 +0.67 +7.39 | 5 of 6 | 1.04x (4.79 bpp) | level |
| Ground079S | Ground | 32.53 (c0053, c0054, c0055) | 0.03 | 31.12 | +1.41 | +1.55 | +1.41 +0.34 +0.04 +0.19 -3.29 +0.51 | 5 of 6 | 1.32x (6.07 bpp) | v2 |
| Tiles134A | Tiles | 42.54 (c0056, c0057, c0058) | 0.02 | 41.99 | +0.55 | +0.86 | +0.55 +0.12 +2.14 +3.62 +0.46 +7.95 | 6 of 6 | 1.11x (5.11 bpp) | v2 |
| Gravel041 | Gravel | 33.75 (c0059, c0060, c0061) | 0.03 | 33.48 | +0.28 | +0.52 | +0.28 -0.28 -1.04 +3.29 -4.66 -0.44 | 2 of 6 | 1.06x (4.88 bpp) | v2 |
| PavingStones075 | PavingStones | 37.10 (c0062, c0063, c0064) | 0.08 | 35.54 | +1.57 | +1.80 | +1.57 +1.40 +2.03 +2.44 -1.32 +5.53 | 5 of 6 | 1.43x (6.56 bpp) | v2 |
| Tiles110 | Tiles | 42.58 (c0065, c0066, c0067) | 0.25 | 42.17 | +0.41 | +0.71 | +0.41 +0.48 +3.61 +3.65 +0.21 +4.40 | 6 of 6 | 1.08x (4.96 bpp) | v2 |
| Road008C | Road | 35.94 (c0068, c0069, c0070) | 0.01 | 34.55 | +1.39 | +1.51 | +1.39 +1.26 +2.44 +0.33 -2.27 +2.48 | 5 of 6 | 1.49x (6.86 bpp) | v2 |
| PavingStones085 | PavingStones | 33.28 (c0071, c0072, c0073) | 0.05 | 31.74 | +1.54 | +1.64 | +1.54 +0.83 +2.04 +1.39 -0.17 +3.86 | 5 of 6 | 1.55x (7.12 bpp) | v2 |
| Gravel025 | Gravel | 32.26 (c0074, c0075, c0076) | 0.09 | 31.37 | +0.88 | +1.04 | +0.88 +0.01 -0.45 +4.47 -5.14 +1.75 | 4 of 6 | 1.19x (5.49 bpp) | v2 |
| WoodFloor036 | WoodFloor | 47.27 (c0077, c0078, c0079) | 0.06 | 45.47 | +1.80 | +1.85 | +1.80 +1.08 +2.57 +2.66 +0.74 +5.60 | 6 of 6 | 1.76x (8.09 bpp) | v2 |
| Ground060 | Ground | 43.92 (c0080, c0081, c0082) | 0.11 | 43.24 | +0.69 | +0.89 | +0.69 +0.35 +2.19 +2.20 -3.09 +3.77 | 5 of 6 | 1.22x (5.63 bpp) | v2 |

## Per material: codec A, headline recipe (4.565 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of three seeds (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| Rock043S | Rock | 30.87 (r2074, r2075, r2076) | 0.08 | 30.66 | +0.21 | +0.34 | +0.21 -0.82 +0.69 +0.96 -5.70 +2.23 | 4 of 6 | 1.04x (4.74 bpp) | headline |
| Ground042 | Ground | 27.28 (r2077, r2078, r2079) | 0.04 | 25.71 | +1.57 | +1.67 | +1.57 +1.11 +0.06 +0.82 -2.57 +2.13 | 5 of 6 | 1.35x (6.14 bpp) | headline |
| Bricks043 | Bricks | 31.73 (r2080, r2081, r2082) | 0.03 | 31.04 | +0.69 | +0.79 | +0.69 +0.45 +0.03 +0.60 -4.22 +3.81 | 5 of 6 | 1.16x (5.30 bpp) | headline |
| CorrugatedSteel008C | CorrugatedSteel | 36.59 (r2083, r2084, r2085) | 0.21 | 38.52 | -1.94 | -1.75 | -1.94 -2.23 -0.81 +0.88 -3.06 +3.93 | 2 of 6 | 0.58x (2.66 bpp) | RTXNTC |
| Ground079S | Ground | 31.98 (r2086, r2087, r2088) | 0.05 | 31.09 | +0.89 | +1.03 | +0.89 +0.14 -0.61 +0.91 -4.11 +0.93 | 4 of 6 | 1.20x (5.49 bpp) | headline |
| Tiles134A | Tiles | 40.27 (r2089, r2090, r2091) | 0.16 | 41.95 | -1.69 | -1.38 | -1.69 -2.09 -0.34 +1.39 -2.71 +4.89 | 2 of 6 | 0.74x (3.38 bpp) | RTXNTC |
| Gravel041 | Gravel | 32.33 (r2092, r2093, r2094) | 0.01 | 33.45 | -1.11 | -0.87 | -1.11 -1.47 -1.47 +3.74 -5.26 -0.11 | 1 of 6 | 0.79x (3.61 bpp) | RTXNTC |
| PavingStones075 | PavingStones | 35.41 (r2095, r2096, r2097) | 0.08 | 35.51 | -0.10 | +0.14 | -0.10 -0.16 +0.21 +1.43 -3.84 +3.53 | 3 of 6 | 0.97x (4.45 bpp) | level |
| Tiles110 | Tiles | 41.04 (r2098, r2099, r2100) | 0.15 | 42.13 | -1.09 | -0.80 | -1.09 -0.72 +2.02 +1.50 -1.49 +2.49 | 3 of 6 | 0.82x (3.75 bpp) | RTXNTC |
| Road008C | Road | 35.36 (r2101, r2102, r2103) | 0.01 | 34.52 | +0.83 | +0.95 | +0.83 +0.97 +1.01 +0.33 -4.15 +1.69 | 5 of 6 | 1.24x (5.66 bpp) | headline |
| PavingStones085 | PavingStones | 32.33 (r2104, r2105, r2106) | 0.07 | 31.71 | +0.61 | +0.71 | +0.61 +0.14 +0.81 +0.86 -2.25 +2.02 | 5 of 6 | 1.17x (5.33 bpp) | headline |
| Gravel025 | Gravel | 30.63 (r2107, r2108, r2109) | 0.06 | 31.34 | -0.71 | -0.55 | -0.71 -1.28 -1.09 +3.71 -6.31 +2.91 | 2 of 6 | 0.86x (3.91 bpp) | RTXNTC |
| WoodFloor036 | WoodFloor | 45.44 (r2110, r2111, r2112) | 0.12 | 45.43 | +0.01 | +0.06 | +0.01 -0.11 +0.93 +1.02 -1.46 +3.20 | 4 of 6 | 1.00x (4.58 bpp) | level |
| Ground060 | Ground | 42.40 (r2113, r2114, r2115) | 0.07 | 43.21 | -0.81 | -0.61 | -0.81 -1.13 +0.58 +1.32 -4.76 +2.95 | 3 of 6 | 0.80x (3.63 bpp) | RTXNTC |

## Per material: against ASTC -exhaustive, the best of five layouts

| material | v2 level 0 | ASTC level 0 at v2's chain memory | that ASTC mix | v2 over ASTC | ASTC memory for v2's quality | levels 0 to 5 above ASTC, per seed | headline level 0 | headline over ASTC | ASTC memory for the headline's quality |
|---|---|---|---|---|---|---|---|---|---|
| Rock043S | 31.87 | 27.88 | color+AO, normal XY+roughness: 8x8 10x10 | +3.99 | 2.07x | 6, 6, 6 | 30.87 | +2.99 | 1.89x |
| Ground042 | 27.52 | 23.06 | color+AO, normal XY+roughness: 10x10 8x8 | +4.46 | 2.33x | 6, 6, 6 | 27.28 | +4.22 | 2.35x |
| Bricks043 | 32.88 | 27.66 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +5.21 | 2.79x | 6, 6, 6 | 31.73 | +4.07 | 2.35x |
| CorrugatedSteel008C | 38.70 | 34.77 | color+roughness, normal XY+AO: 8x8 10x10 | +3.92 | 2.53x | 6, 6, 6 | 36.59 | +1.81 | 1.56x |
| Ground079S | 32.53 | 27.58 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +4.95 | 2.65x | 6, 6, 6 | 31.98 | +4.40 | 2.46x |
| Tiles134A | 42.54 | 36.65 | color+roughness, normal XY+AO: 10x10 8x8 | +5.90 | 2.90x | 6, 6, 6 | 40.27 | +3.62 | 2.01x |
| Gravel041 | 33.75 | 28.43 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +5.32 | 2.65x | 6, 6, 6 | 32.33 | +3.90 | 2.21x |
| PavingStones075 | 37.10 | 32.11 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +4.99 | 2.65x | 6, 6, 6 | 35.41 | +3.30 | 2.21x |
| Tiles110 | 42.58 | 36.48 | color+AO, normal XY+roughness: 8x8 10x10 | +6.11 | 2.54x | 6, 6, 6 | 41.04 | +4.57 | 1.84x |
| Road008C | 35.94 | 32.11 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.83 | 2.65x | 6, 6, 6 | 35.36 | +3.24 | 2.35x |
| PavingStones085 | 33.28 | 29.10 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +4.19 | 2.65x | 6, 6, 6 | 32.33 | +3.23 | 2.35x |
| Gravel025 | 32.26 | 26.77 | color+AO, normal XY+roughness: 10x10 8x8 | +5.48 | 2.65x | 6, 6, 6 | 30.63 | +3.86 | 2.02x |
| WoodFloor036 | 47.27 | 41.18 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +6.09 | 3.62x | 6, 6, 6 | 45.44 | +4.26 | 2.81x |
| Ground060 | 43.92 | 39.59 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +4.34 | 2.41x | 6, 6, 6 | 42.40 | +2.82 | 1.89x |

## Per material: v2 minus the headline recipe

| material | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 | color | normal | roughness | AO | seconds per run, v2 | headline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rock043S | +1.00 | +0.98 | +0.76 | +0.31 | +0.82 | +0.32 | +0.92 | +1.03 | +0.75 | +1.87 | 671 | 270 |
| Ground042 | +0.25 | -0.26 | +0.79 | -0.46 | +1.09 | +0.54 | +0.29 | +0.11 | +1.11 | +0.46 | 666 | 271 |
| Bricks043 | +1.15 | +1.18 | +1.32 | +1.26 | +2.14 | +2.37 | +1.60 | +1.02 | +0.92 | +0.93 | 662 | 272 |
| CorrugatedSteel008C | +2.11 | +1.89 | +2.68 | +2.69 | +3.74 | +3.48 | +1.86 | +2.12 | +2.05 | +4.52 | 668 | 270 |
| Ground079S | +0.55 | +0.22 | +0.67 | -0.67 | +0.88 | -0.38 | +0.50 | +0.57 | +0.71 | +0.57 | 666 | 270 |
| Tiles134A | +2.27 | +2.24 | +2.51 | +2.27 | +3.20 | +3.06 | +2.90 | +2.11 | +2.20 | +2.49 | 664 | 270 |
| Gravel041 | +1.42 | +1.21 | +0.47 | -0.40 | +0.65 | -0.30 | +1.42 | +1.61 | +0.81 | +1.29 | 658 | 270 |
| PavingStones075 | +1.69 | +1.58 | +1.84 | +1.05 | +2.55 | +2.04 | +1.71 | +1.41 | +2.39 | +2.48 | 658 | 270 |
| Tiles110 | +1.54 | +1.23 | +1.63 | +2.18 | +1.69 | +1.93 | +1.44 | +1.76 | +1.82 | +2.05 | 659 | 269 |
| Road008C | +0.58 | +0.31 | +1.43 | +0.04 | +1.92 | +0.84 | +0.35 | +0.86 | +0.32 | +0.67 | 659 | 269 |
| PavingStones085 | +0.96 | +0.71 | +1.24 | +0.55 | +2.12 | +1.87 | +0.51 | +1.29 | +1.42 | +1.14 | 659 | 270 |
| Gravel025 | +1.62 | +1.32 | +0.66 | +0.82 | +1.21 | -1.11 | +1.32 | +1.66 | +1.31 | +2.01 | 661 | 270 |
| WoodFloor036 | +1.83 | +1.20 | +1.65 | +1.67 | +2.22 | +2.43 | +1.99 | +1.48 | +4.69 | +1.22 | 662 | 270 |
| Ground060 | +1.52 | +1.50 | +1.62 | +0.92 | +1.70 | +0.84 | +1.53 | +1.37 | +1.86 | +2.23 | 662 | 270 |

## RTXNTC, every rate: level 0 dB with the INT8 weights (with the FP8 weights)

| material | 1.67 asked, 1.81 bpp | 2.5 asked, 2.70 bpp | 3.75 asked, 4.03 bpp | 5 asked, 5.37 bpp | 6.67 asked, 7.13 bpp | 10 asked, 10.70 bpp | runs |
|---|---|---|---|---|---|---|---|
| Rock043S | 26.60 (26.54) | 28.11 (28.03) | 30.00 (29.89) | 31.64 (31.49) | 33.17 (33.04) | 36.45 (36.36) | i0229 to i0234 |
| Ground042 | 22.41 (22.35) | 23.70 (23.63) | 25.13 (25.05) | 26.57 (26.45) | 28.17 (28.02) | 31.15 (31.12) | i0235 to i0240 |
| Bricks043 | 27.68 (27.62) | 28.86 (28.81) | 30.54 (30.43) | 31.80 (31.70) | 32.83 (32.72) | 35.38 (35.25) | i0241 to i0246 |
| CorrugatedSteel008C | 35.12 (35.02) | 36.65 (36.48) | 38.12 (37.93) | 39.14 (38.96) | 40.38 (40.23) | 42.56 (42.30) | i0247 to i0252 |
| Ground079S | 27.54 (27.44) | 28.94 (28.85) | 30.59 (30.46) | 31.86 (31.70) | 33.55 (33.37) | 35.87 (35.79) | i0253 to i0258 |
| Tiles134A | 38.31 (38.10) | 39.13 (38.95) | 41.38 (41.09) | 42.82 (42.50) | 43.53 (43.30) | 45.70 (45.54) | i0259 to i0264 |
| Gravel041 | 29.64 (29.45) | 31.02 (30.90) | 32.93 (32.70) | 34.22 (33.94) | 35.52 (35.27) | 37.57 (37.40) | i0265 to i0270 |
| PavingStones075 | 32.19 (32.09) | 33.44 (33.32) | 35.05 (34.81) | 36.20 (35.98) | 37.54 (37.34) | 40.24 (39.98) | i0271 to i0276 |
| Tiles110 | 36.89 (36.77) | 39.24 (39.05) | 41.53 (41.20) | 43.04 (42.80) | 44.28 (44.09) | 47.20 (47.17) | i0277 to i0282 |
| Road008C | 31.82 (31.75) | 32.83 (32.77) | 34.07 (33.97) | 35.21 (35.07) | 36.07 (35.97) | 38.43 (38.26) | i0283 to i0288 |
| PavingStones085 | 28.84 (28.78) | 29.85 (29.78) | 31.29 (31.19) | 32.36 (32.27) | 33.29 (33.13) | 35.38 (35.32) | i0289 to i0294 |
| Gravel025 | 27.84 (27.70) | 29.09 (29.00) | 30.79 (30.69) | 32.17 (31.93) | 33.42 (33.22) | 36.08 (35.83) | i0295 to i0300 |
| WoodFloor036 | 41.46 (41.35) | 43.15 (43.15) | 44.87 (44.83) | 46.29 (46.23) | 46.27 (46.14) | 50.00 (49.98) | i0301 to i0306 |
| Ground060 | 40.14 (40.05) | 41.40 (41.27) | 42.84 (42.66) | 43.78 (43.56) | 44.73 (44.52) | 47.36 (47.23) | i0307 to i0312 |

What is not equal between the methods: codec A has three seeds and RTXNTC has one; RTXNTC's training is its default;
the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run.
