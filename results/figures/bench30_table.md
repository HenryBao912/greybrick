# The 30-material benchmark: codec A, ASTC -exhaustive and RTXNTC, full mip chain, 2048

Materials: 30 of the 30 picks of `textures/bench30/selection.json`, drawn by `scripts/select_materials.py` before any result.
Codec A: the frozen headline recipe (one 64,64 decoder, 8 channels, 4-bit small grids, decay 2, 96,000 steps), 4.57 chain bpp, seeds 0, 1, 2, trained on cuda:0, torch 2.15.0+cu132.
ASTC: astcenc 5.7.1 -exhaustive. "Best of five layouts" is the best of all 540 block-size mixes of the five texture layouts of P18 (`results/astc_layout_runs.jsonl`). "Three textures only" is the best of the 216 mixes of one layout, color + normal + (AO, roughness) (`results/bench30_astc_mixes.json`); the first version of this table had only that layout. The two files hold separate encodes of that layout, on two computers: the largest difference of a level PSNR is 0.0000 dB.
RTXNTC: LibNTC version: 0.10.1 HEAD-a8dca62 | Tools version:  main-8311b54, on NVIDIA GeForce RTX 4080, 100000 training steps, seed 1, six rates, our mip chain. Decode: Vulkan, no dithering.
RTXNTC weights: a .ntc file holds two sets of network weights, FP8 and INT8. The decode of the first runs (`results/rtxntc_runs.jsonl`) uses the FP8 set. The runs were made again (`results/rtxntc_int8_runs.jsonl`) and each new file was scored two times through the same Vulkan path: with the FP8 set and with the INT8 set (`--no-coopVec`). Both are scored decodes, not estimates.
All methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Chain bpp = all bits of all levels / texels of level 0.
Rules: the docstring of `scripts/bench30_report.py`; they are the rules of `headline_table.md` and `rtxntc_table.md`.

## Summary

| | range | median | mean | wins |
|---|---|---|---|---|
| Codec A against ASTC, best of five layouts: level 0 at equal chain memory | -0.74 to +10.06 dB | +3.20 dB | +3.39 dB | codec A above ASTC on 29 of 30 materials |
| Codec A against ASTC, best of five layouts: ASTC memory for codec A's level-0 quality | 0.90x to 7.01x | 2.04x | 2.16x | levels 0 to 5 above ASTC, all seeds: 536 of 540 |
| Codec A against ASTC, three textures only: level 0 at equal chain memory | -0.58 to +10.21 dB | +3.52 dB | +3.75 dB | codec A above ASTC on 29 of 30 materials |
| Codec A against ASTC, three textures only: ASTC memory for codec A's level-0 quality | 0.90x to 7.01x | 2.11x | 2.26x | levels 0 to 5 above ASTC, all seeds: 537 of 540 |
| RTXNTC (FP8, first runs, 3.75 rate, 4.03 bpp) against ASTC, best of five layouts: level 0 at equal chain memory | +2.07 to +11.21 dB | +3.32 dB | +4.03 dB | RTXNTC above ASTC on 30 of 30 materials |
| RTXNTC (FP8, first runs) against ASTC, best of five layouts: ASTC memory for RTXNTC's level-0 quality | 1.75x to 7.93x | 2.12x | 2.49x | levels 0 to 5 above ASTC: 178 of 180 |
| RTXNTC (FP8, first runs, 3.75 rate, 4.03 bpp) against ASTC, three textures only: level 0 at equal chain memory | +2.32 to +12.08 dB | +4.23 dB | +4.93 dB | RTXNTC above ASTC on 30 of 30 materials |
| RTXNTC (FP8, first runs) against ASTC, three textures only: ASTC memory for RTXNTC's level-0 quality | 1.77x to 7.93x | 2.20x | 2.60x | levels 0 to 5 above ASTC: 178 of 180 |
| RTXNTC (INT8, new runs, 3.75 rate) against ASTC, best of five layouts: level 0 at equal chain memory | +2.12 to +11.47 dB | +3.38 dB | +4.17 dB | RTXNTC above ASTC on 30 of 30 materials |
| RTXNTC (INT8, new runs) against ASTC, best of five layouts: ASTC memory for RTXNTC's level-0 quality | 1.77x to 7.93x | 2.13x | 2.55x | |
| Codec A minus RTXNTC, level 0 at codec A's memory, first comparison: the first RTXNTC runs, FP8 weights | -4.24 to +2.27 dB | -0.69 dB | -0.68 dB | codec A better on 11, RTXNTC better on 17, level (under 0.2 dB) on 2 |
| Codec A minus RTXNTC, level 0 at codec A's memory, second comparison: the new RTXNTC runs, FP8 weights | -4.25 to +2.32 dB | -0.72 dB | -0.67 dB | codec A better on 11, RTXNTC better on 17, level (under 0.2 dB) on 2 |
| Codec A minus RTXNTC, level 0 at codec A's memory, second comparison: the new RTXNTC runs, INT8 weights | -4.59 to +2.22 dB | -0.83 dB | -0.84 dB | codec A better on 9, RTXNTC better on 17, level (under 0.2 dB) on 4 |
| RTXNTC memory for codec A's level-0 quality (above 1: RTXNTC needs more), first comparison: the first RTXNTC runs, FP8 weights | 0.40x to 1.60x | 0.83x | 0.89x | |
| RTXNTC memory for codec A's level-0 quality (above 1: RTXNTC needs more), second comparison: the new RTXNTC runs, FP8 weights | 0.40x to 1.60x | 0.83x | 0.90x | |
| RTXNTC memory for codec A's level-0 quality (above 1: RTXNTC needs more), second comparison: the new RTXNTC runs, INT8 weights | 0.40x to 1.57x | 0.81x | 0.87x | |

**Between the two neural codecs, with the FP8 weights of RTXNTC (the first runs), RTXNTC wins: it is better on 17 of 30 materials, codec A on 11, level on 2.** Codec A minus RTXNTC: median -0.69 dB, mean -0.68 dB.
**Between the two neural codecs, with the INT8 weights of RTXNTC (the new runs), RTXNTC wins: it is better on 17 of 30 materials, codec A on 9, level on 4.** Codec A minus RTXNTC: median -0.83 dB, mean -0.84 dB.
INT8 minus FP8 at level 0, the same file, 180 new runs: -0.36 to +0.67 dB, median +0.15 dB, mean +0.16 dB. INT8 is the lower one on 6 runs.
Repeat check: the FP8 level 0 of a new run minus the first run of the same name, 180 runs: median -0.002 dB, mean -0.010 dB, largest difference 0.36 dB. Training is not exactly repeatable.
Against ASTC -exhaustive (best of five layouts) at equal chain memory, codec A is above on 29 of 30 materials and RTXNTC on 30 of 30.
ASTC (best of five layouts) is above codec A on: RoofingTiles011B (-0.74 dB).
ASTC (three textures only) is above codec A on: RoofingTiles011B (-0.58 dB).
A memory ratio with > or with "at most" in the tables below is a bound; the ranges, medians and means here use the bound.

## By ambientCG category

ASTC is the best of five layouts. Each cell with two numbers is median (mean).

| category | materials | codec A over ASTC, dB | ASTC memory for codec A's quality | RTXNTC (FP8, first runs) over ASTC, dB | codec A minus RTXNTC, FP8 first runs, dB | its range | better: codec A, RTXNTC, level | codec A minus RTXNTC, INT8 new runs, dB | better: codec A, RTXNTC, level |
|---|---|---|---|---|---|---|---|---|---|
| Tiles, Paving Stones and Roofing Tiles together | 12 | +3.32 (+3.01) | 2.09x (1.90x) | +3.11 (+4.09) | -1.53 (-1.07) | -3.61 to +1.62 | 3, 8, 1 | -1.87 (-1.25) | 2, 8, 2 |
| all other categories together | 18 | +3.14 (+3.65) | 2.04x (2.33x) | +3.37 (+3.98) | -0.19 (-0.42) | -4.24 to +2.27 | 8, 9, 1 | -0.35 (-0.57) | 7, 9, 2 |
| Tiles | 6 | +3.22 (+3.30) | 1.88x (1.82x) | +4.89 (+5.35) | -1.76 (-2.01) | -3.61 to -1.51 | 0, 6, 0 | -1.99 (-2.25) | 0, 6, 0 |
| Paving Stones | 5 | +3.51 (+3.42) | 2.21x (2.20x) | +2.79 (+2.92) | +0.24 (+0.39) | -0.82 to +1.62 | 3, 1, 1 | +0.10 (+0.29) | 2, 1, 2 |
| Bricks | 2 | +1.83 (+1.83) | 1.60x (1.60x) | +3.23 (+3.23) | -1.19 (-1.19) | -1.82 to -0.56 | 0, 2, 0 | -1.37 (-1.37) | 0, 2, 0 |
| Painted Bricks | 2 | +5.17 (+5.17) | 2.39x (2.39x) | +4.02 (+4.02) | +0.70 (+0.70) | +0.36 to +1.04 | 2, 0, 0 | +0.55 (+0.55) | 1, 0, 1 |
| Asphalt | 1 | +6.01 (+6.01) | 2.86x (2.86x) | +3.31 (+3.31) | +2.27 (+2.27) | +2.27 to +2.27 | 1, 0, 0 | +2.22 (+2.22) | 1, 0, 0 |
| Concrete | 1 | +2.80 (+2.80) | 2.21x (2.21x) | +2.07 (+2.07) | +0.79 (+0.79) | +0.79 to +0.79 | 1, 0, 0 | +0.71 (+0.71) | 1, 0, 0 |
| Diamond Plate | 1 | +0.66 (+0.66) | 1.17x (1.17x) | +5.04 (+5.04) | -4.24 (-4.24) | -4.24 to -4.24 | 0, 1, 0 | -4.59 (-4.59) | 0, 1, 0 |
| Fabric | 1 | +10.06 (+10.06) | 7.01x (7.01x) | +11.21 (+11.21) | -1.20 (-1.20) | -1.20 to -1.20 | 0, 1, 0 | -1.26 (-1.26) | 0, 1, 0 |
| Ground | 1 | +1.03 (+1.03) | 1.31x (1.31x) | +2.80 (+2.80) | -1.96 (-1.96) | -1.96 to -1.96 | 0, 1, 0 | -2.11 (-2.11) | 0, 1, 0 |
| Leather | 1 | +6.42 (+6.42) | 3.51x (3.51x) | +4.55 (+4.55) | +1.58 (+1.58) | +1.58 to +1.58 | 1, 0, 0 | +1.51 (+1.51) | 1, 0, 0 |
| Painted Metal | 1 | +4.80 (+4.80) | 2.92x (2.92x) | +3.94 (+3.94) | +0.74 (+0.74) | +0.74 to +0.74 | 1, 0, 0 | +0.68 (+0.68) | 1, 0, 0 |
| Planks | 1 | +3.79 (+3.79) | 2.02x (2.02x) | +2.82 (+2.82) | +0.68 (+0.68) | +0.68 to +0.68 | 1, 0, 0 | +0.55 (+0.55) | 1, 0, 0 |
| Rock | 1 | +2.14 (+2.14) | 1.68x (1.68x) | +3.43 (+3.43) | -1.09 (-1.09) | -1.09 to -1.09 | 0, 1, 0 | -1.29 (-1.29) | 0, 1, 0 |
| Rocks | 1 | +3.01 (+3.01) | 1.68x (1.68x) | +3.50 (+3.50) | -0.55 (-0.55) | -0.55 to -0.55 | 0, 1, 0 | -0.69 (-0.69) | 0, 1, 0 |
| Roofing Tiles | 1 | -0.74 (-0.74) | 0.90x (0.90x) | +2.44 (+2.44) | -2.76 (-2.76) | -2.76 to -2.76 | 0, 1, 0 | -2.95 (-2.95) | 0, 1, 0 |
| Rust | 1 | +2.66 (+2.66) | 2.35x (2.35x) | +2.22 (+2.22) | +0.34 (+0.34) | +0.34 to +0.34 | 1, 0, 0 | +0.25 (+0.25) | 1, 0, 0 |
| Snow | 1 | +3.27 (+3.27) | 1.88x (1.88x) | +2.87 (+2.87) | +0.17 (+0.17) | +0.17 to +0.17 | 0, 0, 1 | -0.00 (-0.00) | 0, 0, 1 |
| Wood Chips | 1 | +4.99 (+4.99) | 2.35x (2.35x) | +6.49 (+6.49) | -1.53 (-1.53) | -1.53 to -1.53 | 0, 1, 0 | -1.79 (-1.79) | 0, 1, 0 |
| Wood Floor | 1 | +0.08 (+0.08) | 1.08x (1.08x) | +2.95 (+2.95) | -2.65 (-2.65) | -2.65 to -2.65 | 0, 1, 0 | -2.83 (-2.83) | 0, 1, 0 |

## Per material: codec A (4.57 chain bpp) against ASTC -exhaustive

| material | category | codec A level 0, seed mean (runs) | ASTC level 0 at equal chain memory, best of five layouts | that ASTC mix | codec A over ASTC, best of five layouts | the same, three textures only | ASTC memory for codec A's quality, best of five layouts | the same, three textures only | levels 0 to 5 above ASTC (best of five layouts), per seed |
|---|---|---|---|---|---|---|---|---|---|
| Leather034D | Leather | 40.47 (r1774, r1775, r1776) | 34.05 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +6.42 | +6.55 | 3.51x | 3.64x | 6, 6, 6 |
| PavingStones035 | Paving Stones | 35.40 (r1777, r1778, r1779) | 31.70 | color+AO, normal XY+roughness: 10x10 8x8 | +3.70 | +3.84 | 2.46x | 2.67x | 6, 6, 6 |
| Bricks113B | Bricks | 35.26 (r1786, r1787, r1788) | 33.92 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +1.34 | +1.48 | 1.54x | 1.75x | 6, 6, 6 |
| Rock061 | Rock | 37.35 (r1795, r1796, r1797) | 35.22 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.14 | +2.26 | 1.68x | 1.80x | 6, 6, 6 |
| RoofingTiles011B | Roofing Tiles | 38.28 (r1804, r1805, r1806) | 39.03 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | -0.74 | -0.58 | 0.90x | 0.90x | 5, 5, 5 |
| Snow010C | Snow | 36.79 (r1813, r1814, r1815) | 33.52 | color+roughness, normal XY+AO: 8x8 10x10 | +3.27 | +4.50 | 1.88x | 1.89x | 6, 6, 6 |
| Tiles099 | Tiles | 39.03 (r1822, r1823, r1824) | 32.11 | color+AO, normal XY+roughness: 8x8 10x10 | +6.92 | +8.83 | 2.18x | 2.25x | 6, 6, 6 |
| PavingStones036 | Paving Stones | 29.65 (r1831, r1832, r1833) | 26.14 | color+AO, normal XY+roughness: 10x10 8x8 | +3.51 | +3.75 | 2.21x | 2.25x | 6, 6, 6 |
| PaintedMetal009 | Painted Metal | 30.62 (r1840, r1841, r1842) | 25.83 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +4.80 | +4.89 | 2.92x | 3.13x | 6, 6, 6 |
| Concrete044D | Concrete | 36.33 (r1849, r1850, r1851) | 33.53 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.80 | +2.86 | 2.21x | 2.21x | 6, 6, 6 |
| PavingStones020 | Paving Stones | 37.74 (r1858, r1859, r1860) | 35.17 | color+roughness, normal XY+AO: 10x10 8x8 | +2.57 | +3.29 | 1.64x | 1.68x | 6, 6, 6 |
| PaintedBricks005 | Painted Bricks | 33.57 (r1867, r1868, r1869) | 29.51 | color+roughness, normal XY+AO: 10x10 8x8 | +4.06 | +4.30 | 2.06x | 2.14x | 6, 6, 6 |
| Planks022 | Planks | 32.58 (r1876, r1877, r1878) | 28.79 | color+roughness, normal XY+AO: 10x10 8x8 | +3.79 | +4.08 | 2.02x | 2.02x | 6, 6, 6 |
| PavingStones148 | Paving Stones | 32.01 (r1885, r1886, r1887) | 28.88 | color+roughness, normal XY+AO: 10x10 8x8 | +3.12 | +3.26 | 2.21x | 2.46x | 6, 6, 6 |
| PavingStones107 | Paving Stones | 32.00 (r1894, r1895, r1896) | 27.82 | color+AO, normal XY+roughness: 8x8 10x10 | +4.18 | +4.44 | 2.46x | 2.60x | 6, 6, 6 |
| Bricks016 | Bricks | 37.03 (r1903, r1904, r1905) | 34.71 | color+roughness, normal XY+AO: 10x10 8x8 | +2.32 | +2.98 | 1.66x | 1.68x | 6, 6, 6 |
| Rust008 | Rust | 38.28 (r1912, r1913, r1914) | 35.61 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.66 | +2.83 | 2.35x | 2.35x | 6, 6, 6 |
| Asphalt026B | Asphalt | 33.28 (r1921, r1922, r1923) | 27.27 | color+AO, normal XY+roughness: 10x10 8x8 | +6.01 | +6.57 | 2.86x | 2.86x | 6, 6, 6 |
| Tiles135B | Tiles | 39.01 (r1930, r1931, r1932) | 36.17 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +2.84 | +3.01 | 1.76x | 1.89x | 6, 6, 6 |
| WoodFloor024 | Wood Floor | 41.59 (r1939, r1940, r1941) | 41.51 | three textures, AO and roughness as L+A: 10x10 12x12 10x10 | +0.08 | +0.24 | 1.08x | 1.11x | 6, 6, 5 |
| Ground094B | Ground | 41.03 (r1948, r1949, r1950) | 40.00 | color+roughness, normal XY+AO: 8x8 10x10 | +1.03 | +1.37 | 1.31x | 1.43x | 6, 6, 6 |
| Tiles108 | Tiles | 45.98 (r1957, r1958, r1959) | 42.37 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +3.61 | +3.78 | 2.39x | 2.60x | 6, 6, 6 |
| Fabric081A | Fabric | 41.70 (r1966, r1967, r1968) | 31.64 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +10.06 | +10.21 | >7.01x | >7.01x | 6, 6, 6 |
| WoodChips001 | Wood Chips | 33.43 (r1975, r1976, r1977) | 28.45 | color+roughness, normal XY+AO: 10x10 8x8 | +4.99 | +5.20 | 2.35x | 2.35x | 6, 6, 6 |
| PaintedBricks003 | Painted Bricks | 40.59 (r1984, r1985, r1986) | 34.30 | color+AO, normal XY+roughness: 10x10 8x8 | +6.29 | +6.85 | 2.71x | 2.97x | 6, 6, 6 |
| Tiles114 | Tiles | 39.44 (r1993, r1994, r1995) | 35.18 | color+roughness, normal XY+AO: 10x10 8x8 | +4.27 | +4.90 | 2.00x | 2.07x | 6, 6, 6 |
| Rocks020 | Rocks | 31.16 (r2002, r2003, r2004) | 28.15 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +3.01 | +3.05 | 1.68x | 1.72x | 6, 6, 6 |
| DiamondPlate006A | Diamond Plate | 44.29 (r2011, r2012, r2013) | 43.63 | color+AO, normal XY+roughness: 10x10 8x8 | +0.66 | +1.30 | 1.17x | 1.43x | 6, 6, 6 |
| Tiles136C | Tiles | 37.86 (r2020, r2021, r2022) | 36.89 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +0.97 | +1.13 | 1.31x | 1.43x | 6, 6, 6 |
| Tiles135C | Tiles | 36.94 (r2029, r2030, r2031) | 35.76 | three textures, AO and roughness as L+A: 12x12 10x10 10x10 | +1.18 | +1.39 | 1.31x | 1.43x | 6, 6, 6 |

## Per material: codec A against RTXNTC, at codec A's memory (4.57 chain bpp)

RTXNTC level 0 is interpolated between its two nearest rates. "First" = the first runs, FP8 weights. "New FP8" and "new INT8" = the two scores of the new runs.

| material | codec A level 0 | RTXNTC level 0: first | new FP8 | new INT8 | codec A minus RTXNTC: first | new FP8 | new INT8 | first, against the best measured run at or under this memory | levels where codec A is above RTXNTC: first | new INT8 | RTXNTC memory for codec A's quality: first | new INT8 | better: first | better: new INT8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | 40.47 | 38.89 | 38.91 | 38.96 | +1.58 | +1.56 | +1.51 | +2.20 (38.27 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 1.49x (6.79 bpp) | 1.44x (6.56 bpp) | codec A | codec A |
| PavingStones035 | 35.40 | 35.38 | 35.42 | 35.55 | +0.02 | -0.02 | -0.15 | +0.45 (34.95 dB at 4.03 bpp) | 4 of 6 | 3 of 6 | 1.01x (4.59 bpp) | 0.96x (4.39 bpp) | level | level |
| Bricks113B | 35.26 | 35.82 | 35.86 | 35.98 | -0.56 | -0.60 | -0.72 | -0.18 (35.43 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.85x (3.86 bpp) | 0.82x (3.73 bpp) | RTXNTC | RTXNTC |
| Rock061 | 37.35 | 38.44 | 38.45 | 38.64 | -1.09 | -1.10 | -1.29 | -0.64 (38.00 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.76x (3.46 bpp) | 0.73x (3.32 bpp) | RTXNTC | RTXNTC |
| RoofingTiles011B | 38.28 | 41.04 | 41.03 | 41.24 | -2.76 | -2.74 | -2.95 | -2.38 (40.66 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.42x (1.93 bpp) | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC | RTXNTC |
| Snow010C | 36.79 | 36.61 | 36.60 | 36.79 | +0.17 | +0.19 | -0.00 | +0.75 (36.04 dB at 4.03 bpp) | 5 of 6 | 4 of 6 | 1.03x (4.72 bpp) | 1.00x (4.56 bpp) | level | level |
| Tiles099 | 39.03 | 40.57 | 40.44 | 41.02 | -1.54 | -1.42 | -1.99 | -1.09 (40.12 dB at 4.03 bpp) | 4 of 6 | 4 of 6 | 0.69x (3.16 bpp) | 0.61x (2.78 bpp) | RTXNTC | RTXNTC |
| PavingStones036 | 29.65 | 28.76 | 28.66 | 28.78 | +0.89 | +0.99 | +0.87 | +1.44 (28.21 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 1.19x (5.45 bpp) | 1.22x (5.55 bpp) | codec A | codec A |
| PaintedMetal009 | 30.62 | 29.88 | 29.88 | 29.95 | +0.74 | +0.74 | +0.68 | +1.31 (29.31 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 1.15x (5.25 bpp) | 1.13x (5.17 bpp) | codec A | codec A |
| Concrete044D | 36.33 | 35.54 | 35.51 | 35.62 | +0.79 | +0.81 | +0.71 | +1.21 (35.12 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 1.23x (5.63 bpp) | 1.19x (5.43 bpp) | codec A | codec A |
| PavingStones020 | 37.74 | 38.56 | 38.57 | 38.68 | -0.82 | -0.84 | -0.95 | -0.34 (38.08 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.82x (3.73 bpp) | 0.80x (3.65 bpp) | RTXNTC | RTXNTC |
| PaintedBricks005 | 33.57 | 33.20 | 33.22 | 33.37 | +0.36 | +0.35 | +0.20 | +0.92 (32.64 dB at 4.03 bpp) | 4 of 6 | 4 of 6 | 1.08x (4.91 bpp) | 1.04x (4.75 bpp) | codec A | level |
| Planks022 | 32.58 | 31.90 | 31.90 | 32.03 | +0.68 | +0.69 | +0.55 | +1.15 (31.44 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 1.17x (5.33 bpp) | 1.12x (5.09 bpp) | codec A | codec A |
| PavingStones148 | 32.01 | 31.77 | 31.76 | 31.91 | +0.24 | +0.25 | +0.10 | +0.70 (31.31 dB at 4.03 bpp) | 4 of 6 | 3 of 6 | 1.06x (4.84 bpp) | 1.02x (4.68 bpp) | codec A | level |
| PavingStones107 | 32.00 | 30.38 | 30.38 | 30.45 | +1.62 | +1.62 | +1.56 | +2.17 (29.83 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 1.48x (6.76 bpp) | 1.44x (6.59 bpp) | codec A | codec A |
| Bricks016 | 37.03 | 38.85 | 38.83 | 39.05 | -1.82 | -1.79 | -2.02 | -1.34 (38.38 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.65x (2.99 bpp) | 0.64x (2.93 bpp) | RTXNTC | RTXNTC |
| Rust008 | 38.28 | 37.93 | 37.95 | 38.02 | +0.34 | +0.33 | +0.25 | +0.81 (37.46 dB at 4.03 bpp) | 3 of 6 | 3 of 6 | 1.08x (4.95 bpp) | 1.06x (4.84 bpp) | codec A | codec A |
| Asphalt026B | 33.28 | 31.01 | 30.96 | 31.06 | +2.27 | +2.32 | +2.22 | +2.85 (30.43 dB at 4.03 bpp) | 6 of 6 | 5 of 6 | 1.60x (7.29 bpp) | 1.57x (7.17 bpp) | codec A | codec A |
| Tiles135B | 39.01 | 40.52 | 40.51 | 40.81 | -1.51 | -1.51 | -1.80 | -0.99 (40.00 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.73x (3.35 bpp) | 0.70x (3.18 bpp) | RTXNTC | RTXNTC |
| WoodFloor024 | 41.59 | 44.24 | 44.27 | 44.42 | -2.65 | -2.68 | -2.83 | -2.16 (43.75 dB at 4.03 bpp) | 3 of 6 | 3 of 6 | 0.57x (2.61 bpp) | 0.55x (2.52 bpp) | RTXNTC | RTXNTC |
| Ground094B | 41.03 | 42.98 | 42.89 | 43.14 | -1.96 | -1.86 | -2.11 | -1.50 (42.52 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.62x (2.83 bpp) | 0.61x (2.79 bpp) | RTXNTC | RTXNTC |
| Tiles108 | 45.98 | 47.69 | 47.69 | 47.97 | -1.71 | -1.71 | -1.99 | -1.23 (47.21 dB at 4.03 bpp) | 4 of 6 | 4 of 6 | 0.62x (2.85 bpp) | 0.60x (2.73 bpp) | RTXNTC | RTXNTC |
| Fabric081A | 41.70 | 42.90 | 42.98 | 42.96 | -1.20 | -1.27 | -1.26 | -0.81 (42.51 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 0.62x (2.83 bpp) | 0.67x (3.04 bpp) | RTXNTC | RTXNTC |
| WoodChips001 | 33.43 | 34.96 | 34.99 | 35.23 | -1.53 | -1.55 | -1.79 | -1.11 (34.54 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.73x (3.33 bpp) | 0.69x (3.17 bpp) | RTXNTC | RTXNTC |
| PaintedBricks003 | 40.59 | 39.54 | 39.52 | 39.68 | +1.04 | +1.06 | +0.91 | +1.68 (38.91 dB at 4.03 bpp) | 5 of 6 | 5 of 6 | 1.20x (5.49 bpp) | 1.14x (5.22 bpp) | codec A | codec A |
| Tiles114 | 39.44 | 43.06 | 42.85 | 43.18 | -3.61 | -3.40 | -3.73 | -3.23 (42.68 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC | RTXNTC |
| Rocks020 | 31.16 | 31.71 | 31.66 | 31.85 | -0.55 | -0.50 | -0.69 | -0.09 (31.24 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.87x (3.96 bpp) | 0.84x (3.83 bpp) | RTXNTC | RTXNTC |
| DiamondPlate006A | 44.29 | 48.52 | 48.54 | 48.88 | -4.24 | -4.25 | -4.59 | -3.80 (48.09 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC | RTXNTC |
| Tiles136C | 37.86 | 39.67 | 39.69 | 39.80 | -1.81 | -1.82 | -1.93 | -1.35 (39.21 dB at 4.03 bpp) | 2 of 6 | 2 of 6 | 0.64x (2.94 bpp) | 0.62x (2.83 bpp) | RTXNTC | RTXNTC |
| Tiles135C | 36.94 | 38.81 | 38.79 | 39.00 | -1.87 | -1.85 | -2.06 | -1.36 (38.30 dB at 4.03 bpp) | 2 of 6 | 1 of 6 | 0.65x (2.96 bpp) | 0.63x (2.86 bpp) | RTXNTC | RTXNTC |

## RTXNTC against ASTC -exhaustive, the 3.75 rate

| material | chain bpp | RTXNTC level 0 dB, FP8 (first run) | over ASTC at equal chain memory, best of five layouts | the same, three textures only | ASTC memory for RTXNTC's level-0 quality, best of five layouts | the same, three textures only | levels 0 to 5 above ASTC (best of five layouts) | RTXNTC level 0 dB, INT8 (new run) | over ASTC, best of five layouts | ASTC memory, best of five layouts |
|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | 4.03 | 38.27 (n0051) | +4.55 | +5.13 | 2.78x | 3.17x | 6 | 38.33 (i0051) | +4.61 | 3.02x |
| PavingStones035 | 4.03 | 34.95 (n0057) | +3.79 | +4.22 | 2.65x | 2.78x | 5 | 35.10 (i0057) | +3.94 | 2.78x |
| Bricks113B | 4.03 | 35.43 (n0063) | +2.28 | +2.40 | 1.98x | 1.98x | 6 | 35.59 (i0063) | +2.43 | 1.98x |
| Rock061 | 4.03 | 38.00 (n0069) | +3.43 | +4.01 | 2.14x | 2.14x | 6 | 38.19 (i0069) | +3.62 | 2.14x |
| RoofingTiles011B | 4.03 | 40.66 (n0075) | +2.44 | +2.82 | 1.75x | 1.98x | 6 | 40.85 (i0075) | +2.63 | 1.98x |
| Snow010C | 4.03 | 36.04 (n0081) | +2.87 | +4.88 | 1.84x | 1.90x | 6 | 36.19 (i0081) | +3.02 | 1.84x |
| Tiles099 | 4.03 | 40.12 (n0087) | +8.41 | +12.08 | 3.30x | 3.30x | 6 | 40.61 (i0087) | +8.90 | 3.30x |
| PavingStones036 | 4.03 | 28.21 (n0093) | +2.36 | +3.06 | 1.90x | 1.90x | 6 | 28.27 (i0093) | +2.43 | 1.90x |
| PaintedMetal009 | 4.03 | 29.31 (n0099) | +3.94 | +4.28 | 2.78x | 2.78x | 6 | 29.35 (i0099) | +3.98 | 2.78x |
| Concrete044D | 4.03 | 35.12 (n0105) | +2.07 | +2.32 | 1.90x | 1.90x | 6 | 35.17 (i0105) | +2.12 | 1.90x |
| PavingStones020 | 4.03 | 38.08 (n0111) | +3.18 | +4.73 | 1.90x | 2.03x | 6 | 38.17 (i0111) | +3.27 | 2.03x |
| PaintedBricks005 | 4.03 | 32.64 (n0117) | +3.32 | +4.25 | 2.12x | 2.14x | 6 | 32.80 (i0117) | +3.47 | 2.14x |
| Planks022 | 4.03 | 31.44 (n0123) | +2.82 | +3.54 | 1.99x | 2.14x | 6 | 31.48 (i0123) | +2.86 | 1.99x |
| PavingStones148 | 4.03 | 31.31 (n0129) | +2.79 | +3.40 | 2.27x | 2.27x | 6 | 31.44 (i0129) | +2.91 | 2.27x |
| PavingStones107 | 4.03 | 29.83 (n0135) | +2.47 | +3.21 | 1.84x | 2.14x | 6 | 29.88 (i0135) | +2.52 | 1.84x |
| Bricks016 | 4.03 | 38.38 (n0141) | +4.18 | +5.58 | 2.50x | 2.50x | 6 | 38.59 (i0141) | +4.39 | 2.50x |
| Rust008 | 4.03 | 37.46 (n0147) | +2.22 | +2.74 | 1.99x | 2.14x | 6 | 37.55 (i0147) | +2.30 | 2.12x |
| Asphalt026B | 4.03 | 30.43 (n0153) | +3.31 | +4.50 | 2.12x | 2.29x | 5 | 30.41 (i0153) | +3.29 | 1.99x |
| Tiles135B | 4.03 | 40.00 (n0159) | +4.17 | +5.10 | 2.36x | 2.65x | 6 | 40.28 (i0159) | +4.45 | 2.65x |
| WoodFloor024 | 4.03 | 43.75 (n0165) | +2.95 | +3.61 | 1.77x | 1.77x | 6 | 43.87 (i0165) | +3.07 | 1.77x |
| Ground094B | 4.03 | 42.52 (n0171) | +2.80 | +3.78 | 1.90x | 2.03x | 6 | 42.62 (i0171) | +2.89 | 2.03x |
| Tiles108 | 4.03 | 47.21 (n0177) | +5.62 | +5.80 | 3.50x | 3.73x | 6 | 47.41 (i0177) | +5.83 | 3.50x |
| Fabric081A | 4.03 | 42.51 (n0183) | +11.21 | +11.33 | >7.93x | >7.93x | 6 | 42.77 (i0183) | +11.47 | >7.93x |
| WoodChips001 | 4.03 | 34.54 (n0189) | +6.49 | +7.64 | 3.02x | 3.02x | 6 | 34.76 (i0189) | +6.71 | 3.30x |
| PaintedBricks003 | 4.03 | 38.91 (n0195) | +4.73 | +6.08 | 2.42x | 2.42x | 6 | 38.93 (i0195) | +4.75 | 2.42x |
| Tiles114 | 4.03 | 42.68 (n0201) | +7.99 | +9.32 | 3.54x | 3.97x | 6 | 42.75 (i0201) | +8.07 | 3.54x |
| Rocks020 | 4.03 | 31.24 (n0207) | +3.50 | +4.19 | 1.90x | 2.03x | 6 | 31.41 (i0207) | +3.67 | 2.03x |
| DiamondPlate006A | 4.03 | 48.09 (n0213) | +5.04 | +6.61 | 2.66x | 2.66x | 6 | 48.44 (i0213) | +5.39 | 2.66x |
| Tiles136C | 4.03 | 39.21 (n0219) | +2.89 | +3.50 | 1.99x | 2.14x | 6 | 39.33 (i0219) | +3.00 | 1.99x |
| Tiles135C | 4.03 | 38.30 (n0225) | +3.03 | +3.86 | 1.99x | 2.27x | 6 | 38.47 (i0225) | +3.20 | 1.99x |

## RTXNTC (FP8, first runs), every rate: level 0 dB (over ASTC at equal chain memory, best of five layouts)

| material | 1.67 asked, 1.81 bpp | 2.5 asked, 2.70 bpp | 3.75 asked, 4.03 bpp | 5 asked, 5.37 bpp | 6.67 asked, 7.13 bpp | 10 asked, 10.70 bpp |
|---|---|---|---|---|---|---|
| Leather034D | 34.97 (no ASTC mix this small) | 36.32 (+3.74) | 38.27 (+4.55) | 39.82 (+5.45) | 40.63 (+5.07) | 44.69 (+6.46) |
| PavingStones035 | 32.62 (no ASTC mix this small) | 33.72 (+3.62) | 34.95 (+3.79) | 36.03 (+3.68) | 37.18 (+3.99) | 39.76 (+4.79) |
| Bricks113B | 32.92 (no ASTC mix this small) | 34.08 (+1.90) | 35.43 (+2.28) | 36.41 (+2.19) | 37.61 (+2.23) | 39.90 (+3.00) |
| Rock061 | 34.98 (no ASTC mix this small) | 36.52 (+3.38) | 38.00 (+3.43) | 39.12 (+3.36) | 40.41 (+3.42) | 42.61 (+3.49) |
| RoofingTiles011B | 38.14 (no ASTC mix this small) | 39.14 (+2.41) | 40.66 (+2.44) | 41.61 (+2.34) | 42.37 (+1.69) | 43.89 (+1.29) |
| Snow010C | 32.53 (no ASTC mix this small) | 34.02 (+3.06) | 36.04 (+2.87) | 37.48 (+3.55) | 38.87 (+2.83) | 41.79 (+2.93) |
| Tiles099 | 34.36 (no ASTC mix this small) | 38.46 (+10.83) | 40.12 (+8.41) | 41.25 (+8.50) | 41.82 (+5.47) | 45.35 (+5.82) |
| PavingStones036 | 25.71 (no ASTC mix this small) | 26.81 (+2.22) | 28.21 (+2.36) | 29.60 (+3.02) | 30.50 (+2.44) | 32.81 (+2.59) |
| PaintedMetal009 | 26.05 (no ASTC mix this small) | 27.50 (+3.24) | 29.31 (+3.94) | 30.75 (+4.44) | 31.78 (+4.48) | 35.19 (+5.88) |
| Concrete044D | 32.80 (no ASTC mix this small) | 33.75 (+1.72) | 35.12 (+2.07) | 36.17 (+2.25) | 37.23 (+2.22) | 39.65 (+2.73) |
| PavingStones020 | 35.08 (no ASTC mix this small) | 36.56 (+3.86) | 38.08 (+3.18) | 39.29 (+3.59) | 40.44 (+2.71) | 42.97 (+3.00) |
| PaintedBricks005 | 29.44 (no ASTC mix this small) | 30.79 (+3.06) | 32.64 (+3.32) | 34.05 (+3.80) | 35.09 (+2.95) | 38.14 (+3.57) |
| Planks022 | 28.29 (no ASTC mix this small) | 29.52 (+2.07) | 31.44 (+2.82) | 32.61 (+3.31) | 33.82 (+2.72) | 36.91 (+3.34) |
| PavingStones148 | 28.71 (no ASTC mix this small) | 29.92 (+2.79) | 31.31 (+2.79) | 32.46 (+3.17) | 33.68 (+3.28) | 36.14 (+4.04) |
| PavingStones107 | 27.16 (no ASTC mix this small) | 28.31 (+2.03) | 29.83 (+2.47) | 31.21 (+2.68) | 32.22 (+3.09) | 35.88 (+3.93) |
| Bricks016 | 35.01 (no ASTC mix this small) | 36.67 (+4.56) | 38.38 (+4.18) | 39.57 (+4.19) | 40.89 (+4.14) | 43.21 (+4.39) |
| Rust008 | 35.00 (no ASTC mix this small) | 36.11 (+2.08) | 37.46 (+2.22) | 38.64 (+2.80) | 39.73 (+2.75) | 42.15 (+2.97) |
| Asphalt026B | 27.32 (no ASTC mix this small) | 28.71 (+3.16) | 30.43 (+3.31) | 31.88 (+4.10) | 33.10 (+3.28) | 37.05 (+4.91) |
| Tiles135B | 36.91 (no ASTC mix this small) | 38.06 (+3.83) | 40.00 (+4.17) | 41.30 (+4.39) | 42.50 (+4.35) | 44.78 (+4.15) |
| WoodFloor024 | 40.14 (no ASTC mix this small) | 41.76 (+2.83) | 43.75 (+2.95) | 44.98 (+2.30) | 45.68 (+1.38) | 47.77 (+1.52) |
| Ground094B | 39.57 (no ASTC mix this small) | 40.86 (+2.79) | 42.52 (+2.80) | 43.68 (+3.03) | 44.72 (+2.61) | 47.00 (+2.70) |
| Tiles108 | 44.28 (no ASTC mix this small) | 45.82 (+5.92) | 47.21 (+5.62) | 48.41 (+5.63) | 48.84 (+4.81) | 51.19 (+5.28) |
| Fabric081A | 38.85 (no ASTC mix this small) | 41.62 (+11.25) | 42.51 (+11.21) | 43.50 (+11.17) | 44.26 (+10.63) | 46.93 (+12.20) |
| WoodChips001 | 30.36 (no ASTC mix this small) | 32.45 (+6.86) | 34.54 (+6.49) | 35.59 (+6.17) | 37.11 (+5.82) | 39.92 (+6.18) |
| PaintedBricks003 | 35.06 (no ASTC mix this small) | 36.73 (+4.37) | 38.91 (+4.73) | 40.50 (+5.69) | 41.77 (+4.87) | 46.31 (+6.47) |
| Tiles114 | 40.53 (no ASTC mix this small) | 41.59 (+9.13) | 42.68 (+7.99) | 43.63 (+7.69) | 44.57 (+6.59) | 45.69 (+5.25) |
| Rocks020 | 28.25 (no ASTC mix this small) | 29.70 (+3.73) | 31.24 (+3.50) | 32.42 (+3.30) | 33.79 (+2.94) | 36.27 (+3.16) |
| DiamondPlate006A | 44.53 (no ASTC mix this small) | 46.17 (+5.08) | 48.09 (+5.04) | 49.18 (+4.79) | 49.85 (+4.28) | 51.43 (+2.50) |
| Tiles136C | 36.35 (no ASTC mix this small) | 37.56 (+2.74) | 39.21 (+2.89) | 40.35 (+3.08) | 41.42 (+2.87) | 43.50 (+2.58) |
| Tiles135C | 35.29 (no ASTC mix this small) | 36.60 (+3.02) | 38.30 (+3.03) | 39.57 (+3.29) | 40.72 (+3.09) | 42.88 (+2.84) |

What is not equal between the methods: codec A has three seeds and RTXNTC has one; RTXNTC groups mip levels and samples
them in training in its own way, and its training length is its default; codec A's recipe was tuned on the hutong wall
and was not changed for these materials. The interpolated column is a straight line between two measured rates, not a run.
The category of Rust008, the one replacement pick, is not in the selection file; it is the category that ambientcg.com lists.
Largest seed spread of codec A's level 0 on these materials: 0.32 dB.
