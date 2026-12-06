# Six surfaces of the scene Hutong After Rain: codec A v2 and the headline recipe, RTXNTC and ASTC -exhaustive, full mip chain, 2048

Materials: the six surface materials of the Unreal scene that are not the brick wall (the wall is a development material). They are mostly assets from online libraries, stored in the scene as 8K JPEG sources and scaled to 2048 (`scripts/hutong_extract.py`); they are not in this repository. Codec A: seed 0. The recipes are the frozen ones, and no setting was changed for these surfaces. The measure that was fixed before the first run is v2 against ASTC (the docstring of `experiments/p26_hutong.py`); the line under "The primary outcome" below is the comparison with RTXNTC, which was added with the same rules as in the reserve test. GreyRoofTiles, LargeGreyTiles, WoodPeelingPaint have no AO map: their AO is constant white, which is the easiest channel a codec can get.

## The primary outcome

Codec A v2 minus RTXNTC (INT8 weights), level 0, at v2's chain memory, RTXNTC on a straight line between two rates.
**6 of 6 materials: median +1.43 dB, mean +1.21 dB, range -0.43 to +1.96 dB. v2 above on 5, RTXNTC above on 1, level (under 0.2 dB) on 0.**
Materials without the records of this comparison: none.

codec A v2: 4.597 chain bpp, seeds 0, batch 65536, trained on mps:0, torch 2.15.0, scored from its files.
codec A, headline recipe: 4.565 chain bpp, seeds 0, batch 16384, trained on mps:0, torch 2.15.0, scored from its files.
RTXNTC: LibNTC version: 0.10.1 HEAD-a8dca62 | Tools version:  main-8311b54, on NVIDIA GeForce RTX 4080, 100000 training steps, seed 1, six rates, our mip chain. Each .ntc file is scored two times through the same Vulkan path, with the INT8 and with the FP8 weights.
ASTC: astcenc -exhaustive, the best of all 540 block-size mixes of the five texture layouts.
All methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Rules: the docstring of `scripts/reserves_report.py`.

## Summary

| | materials | range | median | mean | wins |
|---|---|---|---|---|---|
| codec A v2 minus RTXNTC (INT8), level 0 at its own chain memory | 6 of 6 | -0.43 to +1.96 dB | +1.43 dB | +1.21 dB | above on 5, RTXNTC above on 1, level on 0; levels 0 to 5 above RTXNTC: 28 of 36 |
| RTXNTC (INT8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 6 of 6 | 0.92x to 1.46x | 1.33x | 1.29x | |
| codec A v2 minus RTXNTC (FP8), level 0 at its own chain memory | 6 of 6 | -0.09 to +2.07 dB | +1.56 dB | +1.38 dB | above on 5, RTXNTC above on 0, level on 1; levels 0 to 5 above RTXNTC: 29 of 36 |
| RTXNTC (FP8) memory for the level-0 quality of codec A v2 (above 1: RTXNTC needs more) | 6 of 6 | 0.98x to 1.50x | 1.40x | 1.34x | |
| codec A v2 against ASTC: level 0 at equal chain memory | 6 of 6 | +4.07 to +5.25 dB | +4.50 dB | +4.56 dB | above ASTC on 6 of 6; levels 0 to 5 above ASTC, all seeds: 36 of 36 |
| ASTC memory for the level-0 quality of codec A v2 | 6 of 6 | 2.45x to 2.79x | 2.53x | 2.58x |  |
| codec A, headline recipe minus RTXNTC (INT8), level 0 at its own chain memory | 6 of 6 | -3.40 to +1.24 dB | +0.43 dB | -0.04 dB | above on 5, RTXNTC above on 1, level on 0; levels 0 to 5 above RTXNTC: 26 of 36 |
| RTXNTC (INT8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 6 of 6 | 0.55x to 1.26x | 1.08x | 1.04x | |
| codec A, headline recipe minus RTXNTC (FP8), level 0 at its own chain memory | 6 of 6 | -3.07 to +1.35 dB | +0.56 dB | +0.13 dB | above on 5, RTXNTC above on 1, level on 0; levels 0 to 5 above RTXNTC: 27 of 36 |
| RTXNTC (FP8) memory for the level-0 quality of codec A, headline recipe (above 1: RTXNTC needs more) | 6 of 6 | 0.57x to 1.30x | 1.12x | 1.07x | |
| codec A, headline recipe against ASTC: level 0 at equal chain memory | 6 of 6 | +1.44 to +4.49 dB | +3.57 dB | +3.28 dB | above ASTC on 6 of 6; levels 0 to 5 above ASTC, all seeds: 36 of 36 |
| ASTC memory for the level-0 quality of codec A, headline recipe | 6 of 6 | 1.42x to 2.35x | 2.35x | 2.15x |  |
| v2 minus the headline recipe, level 0 (v2 has 4.597 chain bpp, the headline 4.565) | 6 of 6 | +0.76 to +3.01 dB | +0.97 dB | +1.28 dB | |

codec A v2 minus RTXNTC (INT8) by mip level, median (mean), 6 materials: level 0 +1.43 (+1.21); level 1 +1.16 (+0.96); level 2 +2.01 (+2.14); level 3 +0.81 (+1.05); level 4 -1.78 (-1.85); level 5 +3.48 (+3.41).
codec A, headline recipe minus RTXNTC (INT8) by mip level, median (mean), 6 materials: level 0 +0.43 (-0.04); level 1 +0.49 (-0.16); level 2 +1.61 (+1.09); level 3 +0.76 (+0.84); level 4 -3.66 (-3.70); level 5 +1.96 (+2.27).
v2 minus the headline recipe by mip level, median (mean), 6 materials: level 0 +0.97 (+1.28); level 1 +0.74 (+1.15); level 2 +1.08 (+1.07); level 3 -0.00 (+0.24); level 4 +2.10 (+1.89); level 5 +1.22 (+1.18).
v2 minus the headline recipe by map at level 0, median (mean): color +0.95 (+1.25); normal +0.99 (+1.37); roughness +0.78 (+1.08); ao -0.68 (-0.96).
A memory ratio with > or with "at most" or "over" is a bound; the ranges, medians and means use the bound.

## Per material: codec A v2 (4.597 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of seed 0 (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| BrickPavement02 | BrickPavement | 35.18 (r2236) | 0.00 | 33.22 | +1.96 | +2.07 | +1.96 +1.19 +2.15 +0.61 +0.21 +4.12 | 6 of 6 | 1.46x (6.71 bpp) | v2 |
| CrackedConcrete | CrackedConcrete | 38.30 (r2238) | 0.00 | 36.66 | +1.65 | +1.79 | +1.65 +1.40 +1.57 +0.45 -2.51 +1.99 | 5 of 6 | 1.38x (6.36 bpp) | v2 |
| GreyRoofTiles | GreyRoofTiles | 41.06 (r2240) | 0.00 | 41.49 | -0.43 | -0.09 | -0.43 -0.90 -0.47 +2.18 -3.52 +5.45 | 2 of 6 | 0.92x (4.23 bpp) | RTXNTC |
| LargeGreyTiles | LargeGreyTiles | 38.25 (r2242) | 0.00 | 36.76 | +1.48 | +1.64 | +1.48 +1.91 +4.28 +0.82 -0.64 +4.32 | 5 of 6 | 1.35x (6.22 bpp) | v2 |
| RockTileFloor | RockTileFloor | 33.83 (r2244) | 0.00 | 32.45 | +1.37 | +1.48 | +1.37 +1.13 +1.87 +1.41 -3.62 +1.76 | 5 of 6 | 1.30x (5.98 bpp) | v2 |
| WoodPeelingPaint | WoodPeelingPaint | 38.71 (r2246) | 0.00 | 37.49 | +1.21 | +1.38 | +1.21 +1.05 +3.43 +0.80 -1.05 +2.85 | 5 of 6 | 1.32x (6.05 bpp) | v2 |

## Per material: codec A, headline recipe (4.565 chain bpp) against RTXNTC at the same chain memory

| material | kind (from the id) | level 0, mean of seed 0 (runs) | seed spread | RTXNTC INT8 level 0 on the line | minus RTXNTC INT8 | minus RTXNTC FP8 | minus RTXNTC INT8 on levels 0 to 5 | levels above | RTXNTC INT8 memory for this quality | better |
|---|---|---|---|---|---|---|---|---|---|---|
| BrickPavement02 | BrickPavement | 34.42 (r2237) | 0.00 | 33.18 | +1.24 | +1.35 | +1.24 +0.94 +1.82 +1.26 -2.25 +3.00 | 5 of 6 | 1.26x (5.76 bpp) | headline |
| CrackedConcrete | CrackedConcrete | 37.43 (r2239) | 0.00 | 36.63 | +0.80 | +0.94 | +0.80 +0.61 +0.49 +0.57 -4.26 +1.12 | 5 of 6 | 1.19x (5.45 bpp) | headline |
| GreyRoofTiles | GreyRoofTiles | 38.05 (r2241) | 0.00 | 41.45 | -3.40 | -3.07 | -3.40 -3.87 -2.25 +0.77 -5.89 +3.99 | 2 of 6 | 0.55x (2.51 bpp) | RTXNTC |
| LargeGreyTiles | LargeGreyTiles | 37.12 (r2243) | 0.00 | 36.73 | +0.39 | +0.55 | +0.39 +0.47 +2.72 -0.13 -3.05 +1.89 | 4 of 6 | 1.08x (4.94 bpp) | headline |
| RockTileFloor | RockTileFloor | 32.88 (r2245) | 0.00 | 32.41 | +0.47 | +0.57 | +0.47 +0.51 +1.41 +1.84 -4.44 +2.02 | 5 of 6 | 1.09x (4.96 bpp) | headline |
| WoodPeelingPaint | WoodPeelingPaint | 37.72 (r2247) | 0.00 | 37.46 | +0.26 | +0.42 | +0.26 +0.41 +2.40 +0.76 -2.33 +1.59 | 5 of 6 | 1.05x (4.81 bpp) | headline |

## Per material: against ASTC -exhaustive, the best of five layouts

| material | v2 level 0 | ASTC level 0 at v2's chain memory | that ASTC mix | v2 over ASTC | ASTC memory for v2's quality | levels 0 to 5 above ASTC, per seed | headline level 0 | headline over ASTC | ASTC memory for the headline's quality |
|---|---|---|---|---|---|---|---|---|---|
| BrickPavement02 | 35.18 | 29.93 | color+AO, normal XY+roughness: 8x8 10x10 | +5.25 | 2.79x | 6 | 34.42 | +4.49 | 2.35x |
| CrackedConcrete | 38.30 | 33.79 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 | +4.51 | 2.65x | 6 | 37.43 | +3.63 | 2.35x |
| GreyRoofTiles | 41.06 | 36.61 | color+roughness, normal XY+AO: 8x8 10x10 | +4.45 | 2.53x | 6 | 38.05 | +1.44 | 1.42x |
| LargeGreyTiles | 38.25 | 34.17 | color+roughness, normal XY+AO: 8x8 10x10 | +4.07 | 2.53x | 6 | 37.12 | +2.95 | 2.09x |
| RockTileFloor | 33.83 | 29.24 | color+AO, normal XY+roughness: 8x8 10x10 | +4.59 | 2.45x | 6 | 32.88 | +3.64 | 2.35x |
| WoodPeelingPaint | 38.71 | 34.22 | color+AO, normal XY+roughness: 10x10 8x8 | +4.49 | 2.53x | 6 | 37.72 | +3.50 | 2.35x |

## Per material: v2 minus the headline recipe

| material | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 | color | normal | roughness | AO | seconds per run, v2 | headline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BrickPavement02 | +0.76 | +0.29 | +0.35 | -0.61 | +2.50 | +1.16 | +0.53 | +0.99 | +0.54 | +0.74 | 1501 | 281 |
| CrackedConcrete | +0.88 | +0.82 | +1.10 | -0.08 | +1.78 | +0.90 | +0.90 | +0.82 | +0.52 | +1.49 | 1502 | 279 |
| GreyRoofTiles | +3.01 | +3.00 | +1.81 | +1.45 | +2.42 | +1.50 | +2.86 | +3.49 | +2.22 | -4.04 | 1524 | 277 |
| LargeGreyTiles | +1.12 | +1.47 | +1.57 | +0.97 | +2.44 | +2.45 | +1.38 | +0.82 | +1.64 | -2.11 | 1527 | 274 |
| RockTileFloor | +0.95 | +0.66 | +0.50 | -0.36 | +0.86 | -0.21 | +0.85 | +1.11 | +0.67 | +0.86 | 1483 | 274 |
| WoodPeelingPaint | +0.99 | +0.67 | +1.06 | +0.07 | +1.32 | +1.28 | +1.01 | +0.98 | +0.89 | -2.70 | 1488 | 272 |

## RTXNTC, every rate: level 0 dB with the INT8 weights (with the FP8 weights)

| material | 1.67 asked, 1.81 bpp | 2.5 asked, 2.70 bpp | 3.75 asked, 4.03 bpp | 5 asked, 5.37 bpp | 6.67 asked, 7.13 bpp | 10 asked, 10.70 bpp | runs |
|---|---|---|---|---|---|---|---|
| BrickPavement02 | 29.43 (29.37) | 30.83 (30.77) | 32.57 (32.47) | 34.10 (33.98) | 35.52 (35.35) | 39.36 (39.25) | i0313 to i0318 |
| CrackedConcrete | 33.25 (33.16) | 34.60 (34.53) | 36.15 (36.01) | 37.35 (37.20) | 39.05 (38.84) | 41.69 (41.50) | i0319 to i0324 |
| GreyRoofTiles | 36.56 (36.41) | 38.46 (38.28) | 40.84 (40.53) | 42.37 (42.01) | 43.51 (43.09) | 45.67 (45.52) | i0325 to i0330 |
| LargeGreyTiles | 33.41 (33.35) | 34.57 (34.48) | 36.17 (36.06) | 37.57 (37.36) | 38.96 (38.73) | 42.81 (42.70) | i0331 to i0336 |
| RockTileFloor | 28.35 (28.28) | 29.94 (29.86) | 31.79 (31.70) | 33.36 (33.23) | 34.70 (34.57) | 37.70 (37.63) | i0337 to i0342 |
| WoodPeelingPaint | 33.75 (33.69) | 35.26 (35.15) | 36.91 (36.78) | 38.30 (38.08) | 39.36 (39.22) | 42.66 (42.53) | i0343 to i0348 |

What is not equal between the methods: codec A has seed 0 and RTXNTC has one; RTXNTC's training is its default;
the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run.
