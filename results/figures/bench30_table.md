# The 30-material benchmark: codec A, ASTC -exhaustive and RTXNTC, full mip chain, 2048

Materials: 30 of the 30 picks of `textures/bench30/selection.json`, drawn by `scripts/select_materials.py` before any result.
Codec A: the frozen headline recipe (one 64,64 decoder, 8 channels, 4-bit small grids, decay 2, 96,000 steps), 4.57 chain bpp, seeds 0, 1, 2, trained on cuda:0, torch 2.15.0+cu132.
ASTC: astcenc 5.7.1 -exhaustive, all 216 block-size mixes of the three textures (`results/bench30_astc_mixes.json`).
RTXNTC: LibNTC version: 0.10.1 HEAD-a8dca62 | Tools version:  main-8311b54, on NVIDIA GeForce RTX 4080, 100000 training steps, seed 1, six rates, our mip chain. Decode: Vulkan, no dithering.
All three are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Chain bpp = all bits of all levels / texels of level 0.
Rules: the docstring of `scripts/bench30_report.py`; they are the rules of `headline_table.md` and `rtxntc_table.md`.

## Summary

| | range | median | wins |
|---|---|---|---|
| Codec A against ASTC: level 0 at equal chain memory | -0.58 to +10.21 dB | +3.52 dB | codec A above ASTC on 29 of 30 materials |
| Codec A against ASTC: ASTC memory for codec A's level-0 quality | 0.90x to 7.01x | 2.11x | levels 0 to 5 above ASTC, all seeds: 537 of 540 |
| RTXNTC (3.75 rate, 4.03 bpp) against ASTC: level 0 at equal chain memory | +2.32 to +12.08 dB | +4.23 dB | RTXNTC above ASTC on 30 of 30 materials |
| RTXNTC against ASTC: ASTC memory for RTXNTC's level-0 quality | 1.77x to 7.93x | 2.20x | levels 0 to 5 above ASTC: 178 of 180 |
| Codec A minus RTXNTC, level 0 at codec A's memory | -4.24 to +2.27 dB | -0.69 dB | codec A better on 11, RTXNTC better on 17, level (under 0.2 dB) on 2 |
| RTXNTC memory for codec A's level-0 quality (above 1: RTXNTC needs more) | 0.40x to 1.60x | 0.83x | |

**Between the two neural codecs, RTXNTC wins this benchmark: it is better on 17 of 30 materials, codec A on 11.** The median of codec A minus RTXNTC is -0.69 dB.
Against ASTC -exhaustive at equal chain memory, codec A is above on 29 of 30 materials and RTXNTC on 30 of 30.
ASTC is above codec A on: RoofingTiles011B (-0.58 dB).
A memory ratio with > or with "at most" in the tables below is a bound; the ranges and medians here use the bound.

## By ambientCG category

| category | materials | codec A over ASTC, median dB | ASTC memory for codec A's quality, median | RTXNTC over ASTC, median dB | codec A minus RTXNTC, median dB (range) | better: codec A, RTXNTC, level |
|---|---|---|---|---|---|---|
| Tiles, Paving Stones and Roofing Tiles together | 12 | +3.52 | 2.16x | +4.04 | -1.53 (-3.61 to +1.62) | 3, 8, 1 |
| all other categories together | 18 | +3.57 | 2.08x | +4.26 | -0.19 (-4.24 to +2.27) | 8, 9, 1 |
| Tiles | 6 | +3.40 | 1.98x | +5.45 | -1.76 (-3.61 to -1.51) | 0, 6, 0 |
| Paving Stones | 5 | +3.75 | 2.46x | +3.40 | +0.24 (-0.82 to +1.62) | 3, 1, 1 |
| Bricks | 2 | +2.23 | 1.72x | +3.99 | -1.19 (-1.82 to -0.56) | 0, 2, 0 |
| Painted Bricks | 2 | +5.58 | 2.56x | +5.16 | +0.70 (+0.36 to +1.04) | 2, 0, 0 |
| Asphalt | 1 | +6.57 | 2.86x | +4.50 | +2.27 (+2.27 to +2.27) | 1, 0, 0 |
| Concrete | 1 | +2.86 | 2.21x | +2.32 | +0.79 (+0.79 to +0.79) | 1, 0, 0 |
| Diamond Plate | 1 | +1.30 | 1.43x | +6.61 | -4.24 (-4.24 to -4.24) | 0, 1, 0 |
| Fabric | 1 | +10.21 | 7.01x | +11.33 | -1.20 (-1.20 to -1.20) | 0, 1, 0 |
| Ground | 1 | +1.37 | 1.43x | +3.78 | -1.96 (-1.96 to -1.96) | 0, 1, 0 |
| Leather | 1 | +6.55 | 3.64x | +5.13 | +1.58 (+1.58 to +1.58) | 1, 0, 0 |
| Painted Metal | 1 | +4.89 | 3.13x | +4.28 | +0.74 (+0.74 to +0.74) | 1, 0, 0 |
| Planks | 1 | +4.08 | 2.02x | +3.54 | +0.68 (+0.68 to +0.68) | 1, 0, 0 |
| Rock | 1 | +2.26 | 1.80x | +4.01 | -1.09 (-1.09 to -1.09) | 0, 1, 0 |
| Rocks | 1 | +3.05 | 1.72x | +4.19 | -0.55 (-0.55 to -0.55) | 0, 1, 0 |
| Roofing Tiles | 1 | -0.58 | 0.90x | +2.82 | -2.76 (-2.76 to -2.76) | 0, 1, 0 |
| Rust | 1 | +2.83 | 2.35x | +2.74 | +0.34 (+0.34 to +0.34) | 1, 0, 0 |
| Snow | 1 | +4.50 | 1.89x | +4.88 | +0.17 (+0.17 to +0.17) | 0, 0, 1 |
| Wood Chips | 1 | +5.20 | 2.35x | +7.64 | -1.53 (-1.53 to -1.53) | 0, 1, 0 |
| Wood Floor | 1 | +0.24 | 1.11x | +3.61 | -2.65 (-2.65 to -2.65) | 0, 1, 0 |

## Per material, at codec A's memory (4.57 chain bpp)

| material | category | ASTC level 0 | RTXNTC level 0, interpolated | codec A level 0, seed mean (runs) | codec A over ASTC | ASTC memory for codec A's quality | levels 0 to 5 above ASTC, per seed | codec A minus RTXNTC | the same against the best measured RTXNTC run at or under this memory | levels where codec A is above RTXNTC | RTXNTC memory for codec A's quality | better of the two neural codecs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leather034D | Leather | 33.92 | 38.89 | 40.47 (r1774, r1775, r1776) | +6.55 | 3.64x | 6, 6, 6 | +1.58 | +2.20 (38.27 dB at 4.03 bpp) | 5 of 6 | 1.49x (6.79 bpp) | codec A |
| PavingStones035 | Paving Stones | 31.56 | 35.38 | 35.40 (r1777, r1778, r1779) | +3.84 | 2.67x | 6, 6, 6 | +0.02 | +0.45 (34.95 dB at 4.03 bpp) | 4 of 6 | 1.01x (4.59 bpp) | level |
| Bricks113B | Bricks | 33.78 | 35.82 | 35.26 (r1786, r1787, r1788) | +1.48 | 1.75x | 6, 6, 6 | -0.56 | -0.18 (35.43 dB at 4.03 bpp) | 2 of 6 | 0.85x (3.86 bpp) | RTXNTC |
| Rock061 | Rock | 35.09 | 38.44 | 37.35 (r1795, r1796, r1797) | +2.26 | 1.80x | 6, 6, 6 | -1.09 | -0.64 (38.00 dB at 4.03 bpp) | 2 of 6 | 0.76x (3.46 bpp) | RTXNTC |
| RoofingTiles011B | Roofing Tiles | 38.86 | 41.04 | 38.28 (r1804, r1805, r1806) | -0.58 | 0.90x | 5, 5, 5 | -2.76 | -2.38 (40.66 dB at 4.03 bpp) | 2 of 6 | 0.42x (1.93 bpp) | RTXNTC |
| Snow010C | Snow | 32.28 | 36.61 | 36.79 (r1813, r1814, r1815) | +4.50 | 1.89x | 6, 6, 6 | +0.17 | +0.75 (36.04 dB at 4.03 bpp) | 5 of 6 | 1.03x (4.72 bpp) | level |
| Tiles099 | Tiles | 30.20 | 40.57 | 39.03 (r1822, r1823, r1824) | +8.83 | 2.25x | 6, 6, 6 | -1.54 | -1.09 (40.12 dB at 4.03 bpp) | 4 of 6 | 0.69x (3.16 bpp) | RTXNTC |
| PavingStones036 | Paving Stones | 25.90 | 28.76 | 29.65 (r1831, r1832, r1833) | +3.75 | 2.25x | 6, 6, 6 | +0.89 | +1.44 (28.21 dB at 4.03 bpp) | 5 of 6 | 1.19x (5.45 bpp) | codec A |
| PaintedMetal009 | Painted Metal | 25.74 | 29.88 | 30.62 (r1840, r1841, r1842) | +4.89 | 3.13x | 6, 6, 6 | +0.74 | +1.31 (29.31 dB at 4.03 bpp) | 5 of 6 | 1.15x (5.25 bpp) | codec A |
| Concrete044D | Concrete | 33.47 | 35.54 | 36.33 (r1849, r1850, r1851) | +2.86 | 2.21x | 6, 6, 6 | +0.79 | +1.21 (35.12 dB at 4.03 bpp) | 5 of 6 | 1.23x (5.63 bpp) | codec A |
| PavingStones020 | Paving Stones | 34.45 | 38.56 | 37.74 (r1858, r1859, r1860) | +3.29 | 1.68x | 6, 6, 6 | -0.82 | -0.34 (38.08 dB at 4.03 bpp) | 2 of 6 | 0.82x (3.73 bpp) | RTXNTC |
| PaintedBricks005 | Painted Bricks | 29.27 | 33.20 | 33.57 (r1867, r1868, r1869) | +4.30 | 2.14x | 6, 6, 6 | +0.36 | +0.92 (32.64 dB at 4.03 bpp) | 4 of 6 | 1.08x (4.91 bpp) | codec A |
| Planks022 | Planks | 28.50 | 31.90 | 32.58 (r1876, r1877, r1878) | +4.08 | 2.02x | 6, 6, 6 | +0.68 | +1.15 (31.44 dB at 4.03 bpp) | 5 of 6 | 1.17x (5.33 bpp) | codec A |
| PavingStones148 | Paving Stones | 28.75 | 31.77 | 32.01 (r1885, r1886, r1887) | +3.26 | 2.46x | 6, 6, 6 | +0.24 | +0.70 (31.31 dB at 4.03 bpp) | 4 of 6 | 1.06x (4.84 bpp) | codec A |
| PavingStones107 | Paving Stones | 27.57 | 30.38 | 32.00 (r1894, r1895, r1896) | +4.44 | 2.60x | 6, 6, 6 | +1.62 | +2.17 (29.83 dB at 4.03 bpp) | 5 of 6 | 1.48x (6.76 bpp) | codec A |
| Bricks016 | Bricks | 34.06 | 38.85 | 37.03 (r1903, r1904, r1905) | +2.98 | 1.68x | 6, 6, 6 | -1.82 | -1.34 (38.38 dB at 4.03 bpp) | 2 of 6 | 0.65x (2.99 bpp) | RTXNTC |
| Rust008 | Rust | 35.45 | 37.93 | 38.28 (r1912, r1913, r1914) | +2.83 | 2.35x | 6, 6, 6 | +0.34 | +0.81 (37.46 dB at 4.03 bpp) | 3 of 6 | 1.08x (4.95 bpp) | codec A |
| Asphalt026B | Asphalt | 26.71 | 31.01 | 33.28 (r1921, r1922, r1923) | +6.57 | 2.86x | 6, 6, 6 | +2.27 | +2.85 (30.43 dB at 4.03 bpp) | 6 of 6 | 1.60x (7.29 bpp) | codec A |
| Tiles135B | Tiles | 35.99 | 40.52 | 39.01 (r1930, r1931, r1932) | +3.01 | 1.89x | 6, 6, 6 | -1.51 | -0.99 (40.00 dB at 4.03 bpp) | 2 of 6 | 0.73x (3.35 bpp) | RTXNTC |
| WoodFloor024 | Wood Floor | 41.34 | 44.24 | 41.59 (r1939, r1940, r1941) | +0.24 | 1.11x | 6, 6, 6 | -2.65 | -2.16 (43.75 dB at 4.03 bpp) | 3 of 6 | 0.57x (2.61 bpp) | RTXNTC |
| Ground094B | Ground | 39.66 | 42.98 | 41.03 (r1948, r1949, r1950) | +1.37 | 1.43x | 6, 6, 6 | -1.96 | -1.50 (42.52 dB at 4.03 bpp) | 2 of 6 | 0.62x (2.83 bpp) | RTXNTC |
| Tiles108 | Tiles | 42.20 | 47.69 | 45.98 (r1957, r1958, r1959) | +3.78 | 2.60x | 6, 6, 6 | -1.71 | -1.23 (47.21 dB at 4.03 bpp) | 4 of 6 | 0.62x (2.85 bpp) | RTXNTC |
| Fabric081A | Fabric | 31.49 | 42.90 | 41.70 (r1966, r1967, r1968) | +10.21 | >7.01x | 6, 6, 6 | -1.20 | -0.81 (42.51 dB at 4.03 bpp) | 5 of 6 | 0.62x (2.83 bpp) | RTXNTC |
| WoodChips001 | Wood Chips | 28.23 | 34.96 | 33.43 (r1975, r1976, r1977) | +5.20 | 2.35x | 6, 6, 6 | -1.53 | -1.11 (34.54 dB at 4.03 bpp) | 2 of 6 | 0.73x (3.33 bpp) | RTXNTC |
| PaintedBricks003 | Painted Bricks | 33.74 | 39.54 | 40.59 (r1984, r1985, r1986) | +6.85 | 2.97x | 6, 6, 6 | +1.04 | +1.68 (38.91 dB at 4.03 bpp) | 5 of 6 | 1.20x (5.49 bpp) | codec A |
| Tiles114 | Tiles | 34.54 | 43.06 | 39.44 (r1993, r1994, r1995) | +4.90 | 2.07x | 6, 6, 6 | -3.61 | -3.23 (42.68 dB at 4.03 bpp) | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Rocks020 | Rocks | 28.11 | 31.71 | 31.16 (r2002, r2003, r2004) | +3.05 | 1.72x | 6, 6, 6 | -0.55 | -0.09 (31.24 dB at 4.03 bpp) | 2 of 6 | 0.87x (3.96 bpp) | RTXNTC |
| DiamondPlate006A | Diamond Plate | 42.99 | 48.52 | 44.29 (r2011, r2012, r2013) | +1.30 | 1.43x | 6, 6, 6 | -4.24 | -3.80 (48.09 dB at 4.03 bpp) | 2 of 6 | at most 0.40x (reached at 1.81 bpp, the lowest rate run) | RTXNTC |
| Tiles136C | Tiles | 36.73 | 39.67 | 37.86 (r2020, r2021, r2022) | +1.13 | 1.43x | 6, 6, 6 | -1.81 | -1.35 (39.21 dB at 4.03 bpp) | 2 of 6 | 0.64x (2.94 bpp) | RTXNTC |
| Tiles135C | Tiles | 35.55 | 38.81 | 36.94 (r2029, r2030, r2031) | +1.39 | 1.43x | 6, 6, 6 | -1.87 | -1.36 (38.30 dB at 4.03 bpp) | 2 of 6 | 0.65x (2.96 bpp) | RTXNTC |

## RTXNTC against ASTC -exhaustive, the 3.75 rate

| material | chain bpp | RTXNTC level 0 dB (run) | level 0 over ASTC at equal chain memory | ASTC memory for RTXNTC's level-0 quality | levels 0 to 5 above ASTC |
|---|---|---|---|---|---|
| Leather034D | 4.03 | 38.27 (n0051) | +5.13 | 3.17x | 6 |
| PavingStones035 | 4.03 | 34.95 (n0057) | +4.22 | 2.78x | 5 |
| Bricks113B | 4.03 | 35.43 (n0063) | +2.40 | 1.98x | 6 |
| Rock061 | 4.03 | 38.00 (n0069) | +4.01 | 2.14x | 6 |
| RoofingTiles011B | 4.03 | 40.66 (n0075) | +2.82 | 1.98x | 6 |
| Snow010C | 4.03 | 36.04 (n0081) | +4.88 | 1.90x | 6 |
| Tiles099 | 4.03 | 40.12 (n0087) | +12.08 | 3.30x | 6 |
| PavingStones036 | 4.03 | 28.21 (n0093) | +3.06 | 1.90x | 6 |
| PaintedMetal009 | 4.03 | 29.31 (n0099) | +4.28 | 2.78x | 6 |
| Concrete044D | 4.03 | 35.12 (n0105) | +2.32 | 1.90x | 6 |
| PavingStones020 | 4.03 | 38.08 (n0111) | +4.73 | 2.03x | 6 |
| PaintedBricks005 | 4.03 | 32.64 (n0117) | +4.25 | 2.14x | 6 |
| Planks022 | 4.03 | 31.44 (n0123) | +3.54 | 2.14x | 6 |
| PavingStones148 | 4.03 | 31.31 (n0129) | +3.40 | 2.27x | 6 |
| PavingStones107 | 4.03 | 29.83 (n0135) | +3.21 | 2.14x | 6 |
| Bricks016 | 4.03 | 38.38 (n0141) | +5.58 | 2.50x | 6 |
| Rust008 | 4.03 | 37.46 (n0147) | +2.74 | 2.14x | 6 |
| Asphalt026B | 4.03 | 30.43 (n0153) | +4.50 | 2.29x | 5 |
| Tiles135B | 4.03 | 40.00 (n0159) | +5.10 | 2.65x | 6 |
| WoodFloor024 | 4.03 | 43.75 (n0165) | +3.61 | 1.77x | 6 |
| Ground094B | 4.03 | 42.52 (n0171) | +3.78 | 2.03x | 6 |
| Tiles108 | 4.03 | 47.21 (n0177) | +5.80 | 3.73x | 6 |
| Fabric081A | 4.03 | 42.51 (n0183) | +11.33 | >7.93x | 6 |
| WoodChips001 | 4.03 | 34.54 (n0189) | +7.64 | 3.02x | 6 |
| PaintedBricks003 | 4.03 | 38.91 (n0195) | +6.08 | 2.42x | 6 |
| Tiles114 | 4.03 | 42.68 (n0201) | +9.32 | 3.97x | 6 |
| Rocks020 | 4.03 | 31.24 (n0207) | +4.19 | 2.03x | 6 |
| DiamondPlate006A | 4.03 | 48.09 (n0213) | +6.61 | 2.66x | 6 |
| Tiles136C | 4.03 | 39.21 (n0219) | +3.50 | 2.14x | 6 |
| Tiles135C | 4.03 | 38.30 (n0225) | +3.86 | 2.27x | 6 |

## RTXNTC, every rate: level 0 dB (over ASTC at equal chain memory)

| material | 1.67 asked, 1.81 bpp | 2.5 asked, 2.70 bpp | 3.75 asked, 4.03 bpp | 5 asked, 5.37 bpp | 6.67 asked, 7.13 bpp | 10 asked, 10.70 bpp |
|---|---|---|---|---|---|---|
| Leather034D | 34.97 (no ASTC mix this small) | 36.32 (no ASTC mix this small) | 38.27 (+5.13) | 39.82 (+5.60) | 40.63 (+5.26) | 44.69 (+6.76) |
| PavingStones035 | 32.62 (no ASTC mix this small) | 33.72 (no ASTC mix this small) | 34.95 (+4.22) | 36.03 (+4.24) | 37.18 (+4.08) | 39.76 (+4.96) |
| Bricks113B | 32.92 (no ASTC mix this small) | 34.08 (no ASTC mix this small) | 35.43 (+2.40) | 36.41 (+2.37) | 37.61 (+2.41) | 39.90 (+3.22) |
| Rock061 | 34.98 (no ASTC mix this small) | 36.52 (no ASTC mix this small) | 38.00 (+4.01) | 39.12 (+3.63) | 40.41 (+3.58) | 42.61 (+3.66) |
| RoofingTiles011B | 38.14 (no ASTC mix this small) | 39.14 (no ASTC mix this small) | 40.66 (+2.82) | 41.61 (+2.59) | 42.37 (+1.88) | 43.89 (+1.51) |
| Snow010C | 32.53 (no ASTC mix this small) | 34.02 (no ASTC mix this small) | 36.04 (+4.88) | 37.48 (+4.01) | 38.87 (+3.23) | 41.79 (+3.31) |
| Tiles099 | 34.36 (no ASTC mix this small) | 38.46 (no ASTC mix this small) | 40.12 (+12.08) | 41.25 (+8.54) | 41.82 (+5.57) | 45.35 (+6.02) |
| PavingStones036 | 25.71 (no ASTC mix this small) | 26.81 (no ASTC mix this small) | 28.21 (+3.06) | 29.60 (+3.06) | 30.50 (+2.50) | 32.81 (+2.69) |
| PaintedMetal009 | 26.05 (no ASTC mix this small) | 27.50 (no ASTC mix this small) | 29.31 (+4.28) | 30.75 (+4.65) | 31.78 (+4.62) | 35.19 (+6.05) |
| Concrete044D | 32.80 (no ASTC mix this small) | 33.75 (no ASTC mix this small) | 35.12 (+2.32) | 36.17 (+2.32) | 37.23 (+2.31) | 39.65 (+2.86) |
| PavingStones020 | 35.08 (no ASTC mix this small) | 36.56 (no ASTC mix this small) | 38.08 (+4.73) | 39.29 (+3.66) | 40.44 (+2.81) | 42.97 (+3.13) |
| PaintedBricks005 | 29.44 (no ASTC mix this small) | 30.79 (no ASTC mix this small) | 32.64 (+4.25) | 34.05 (+3.86) | 35.09 (+3.05) | 38.14 (+3.71) |
| Planks022 | 28.29 (no ASTC mix this small) | 29.52 (no ASTC mix this small) | 31.44 (+3.54) | 32.61 (+3.34) | 33.82 (+2.75) | 36.91 (+3.40) |
| PavingStones148 | 28.71 (no ASTC mix this small) | 29.92 (no ASTC mix this small) | 31.31 (+3.40) | 32.46 (+3.39) | 33.68 (+3.41) | 36.14 (+4.23) |
| PavingStones107 | 27.16 (no ASTC mix this small) | 28.31 (no ASTC mix this small) | 29.83 (+3.21) | 31.21 (+3.48) | 32.22 (+3.10) | 35.88 (+3.95) |
| Bricks016 | 35.01 (no ASTC mix this small) | 36.67 (no ASTC mix this small) | 38.38 (+5.58) | 39.57 (+4.44) | 40.89 (+4.25) | 43.21 (+4.52) |
| Rust008 | 35.00 (no ASTC mix this small) | 36.11 (no ASTC mix this small) | 37.46 (+2.74) | 38.64 (+2.98) | 39.73 (+2.98) | 42.15 (+3.29) |
| Asphalt026B | 27.32 (no ASTC mix this small) | 28.71 (no ASTC mix this small) | 30.43 (+4.50) | 31.88 (+4.13) | 33.10 (+3.33) | 37.05 (+4.99) |
| Tiles135B | 36.91 (no ASTC mix this small) | 38.06 (no ASTC mix this small) | 40.00 (+5.10) | 41.30 (+5.12) | 42.50 (+4.70) | 44.78 (+4.39) |
| WoodFloor024 | 40.14 (no ASTC mix this small) | 41.76 (no ASTC mix this small) | 43.75 (+3.61) | 44.98 (+2.59) | 45.68 (+1.79) | 47.77 (+1.83) |
| Ground094B | 39.57 (no ASTC mix this small) | 40.86 (no ASTC mix this small) | 42.52 (+3.78) | 43.68 (+3.27) | 44.72 (+2.88) | 47.00 (+3.12) |
| Tiles108 | 44.28 (no ASTC mix this small) | 45.82 (no ASTC mix this small) | 47.21 (+5.80) | 48.41 (+5.87) | 48.84 (+5.13) | 51.19 (+5.67) |
| Fabric081A | 38.85 (no ASTC mix this small) | 41.62 (no ASTC mix this small) | 42.51 (+11.33) | 43.50 (+11.41) | 44.26 (+10.91) | 46.93 (+12.53) |
| WoodChips001 | 30.36 (no ASTC mix this small) | 32.45 (no ASTC mix this small) | 34.54 (+7.64) | 35.59 (+6.23) | 37.11 (+5.90) | 39.92 (+6.32) |
| PaintedBricks003 | 35.06 (no ASTC mix this small) | 36.73 (no ASTC mix this small) | 38.91 (+6.08) | 40.50 (+5.78) | 41.77 (+5.02) | 46.31 (+6.67) |
| Tiles114 | 40.53 (no ASTC mix this small) | 41.59 (no ASTC mix this small) | 42.68 (+9.32) | 43.63 (+7.88) | 44.57 (+6.88) | 45.69 (+5.70) |
| Rocks020 | 28.25 (no ASTC mix this small) | 29.70 (no ASTC mix this small) | 31.24 (+4.19) | 32.42 (+3.35) | 33.79 (+3.02) | 36.27 (+3.28) |
| DiamondPlate006A | 44.53 (no ASTC mix this small) | 46.17 (no ASTC mix this small) | 48.09 (+6.61) | 49.18 (+5.77) | 49.85 (+4.69) | 51.43 (+3.02) |
| Tiles136C | 36.35 (no ASTC mix this small) | 37.56 (no ASTC mix this small) | 39.21 (+3.50) | 40.35 (+3.38) | 41.42 (+3.07) | 43.50 (+2.79) |
| Tiles135C | 35.29 (no ASTC mix this small) | 36.60 (no ASTC mix this small) | 38.30 (+3.86) | 39.57 (+3.79) | 40.72 (+3.35) | 42.88 (+3.13) |

What is not equal between the methods: codec A has three seeds and RTXNTC has one; RTXNTC groups mip levels and samples
them in training in its own way, and its training length is its default; codec A's recipe was tuned on the hutong wall
and was not changed for these materials. The interpolated column is a straight line between two measured rates, not a run.
The category of Rust008, the one replacement pick, is not in the selection file; it is the category that ambientcg.com lists.
Largest seed spread of codec A's level 0 on these materials: 0.32 dB.
