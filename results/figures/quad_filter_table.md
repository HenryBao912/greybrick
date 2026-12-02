# Quad-shared filtering: one or two decodes per pixel, a single frame, nothing random, 2048, full chain (decay 2)

A 2x2 pixel quad decodes one 2x2 block of texels (one texel per pixel) and shares it through dfdx / dfdy; each pixel blends the block.
"Two blocks" does this on both mip levels and blends them. "Greedy" picks the four most useful texels of the quad (Python only).
All-channel PSNR of the rendered ground plane, 1280x720. Hutong wall: downsampled from an 8K source; others: ambientCG 2K files as shipped.
Our 64,64 decoder, the headline chain files (seed 0). ASTC: -thorough, the chain of equal memory, hardware trilinear.

## Default camera, against the trilinear view of the reference

| material | ASTC, hardware trilinear | ours, full trilinear (8 decodes) | two blocks (2) | one block (1) (run) | greedy (1) | point sampling (1) | stochastic, 1 frame; 8 frames | the uncompressed reference through one block; two blocks |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 34.09 | 42.16 | 37.40 | 35.20 (r1443) | 35.90 | 32.17 | 29.89; 39.11 | 36.13; 38.91 |
| acg_tiles101 | 32.90 | 47.05 | 34.22 | 31.35 (r1458) | 31.31 | 27.17 | 24.42; 35.72 | 31.51; 34.47 |
| acg_ground054 | 35.68 | 41.10 | 38.05 | 36.23 (r1462) | 36.90 | 33.77 | 31.80; 39.27 | 37.53; 40.37 |
| acg_woodfloor051 | 46.96 | 52.03 | 45.65 | 43.06 (r1467) | 44.19 | 40.61 | 37.98; 48.53 | 43.72; 46.76 |
| acg_fabric061 | 34.12 | 42.94 | 36.16 | 33.97 (r1475) | 34.33 | 30.03 | 27.65; 37.72 | 34.54; 37.08 |
| acg_rock035 | 29.61 | 38.43 | 34.32 | 32.14 (r1482) | 32.66 | 28.92 | 26.64; 35.37 | 33.23; 36.13 |
| acg_bark012 | 30.98 | 37.35 | 34.18 | 32.12 (r1487) | 32.35 | 29.00 | 26.66; 34.64 | 33.58; 36.64 |
| standin_bricks | 34.24 | 39.53 | 36.01 | 33.97 (r1452) | 34.68 | 31.24 | 28.76; 37.38 | 35.48; 38.34 |

## Over ASTC with hardware trilinear, eight materials, against the trilinear view of the reference

Each cell: range, median, and on how many materials of eight we are above ASTC.

| mode (64,64 decoder) | default camera | steep camera | grazing camera | close camera |
|---|---|---|---|---|
| full trilinear, 8 decodes | +5.07 to +14.15, +7.22, 8 of 8 | +1.66 to +9.04, +5.48, 8 of 8 | +7.86 to +17.14, +9.19, 8 of 8 | +1.01 to +9.21, +4.61, 8 of 8 |
| two blocks, 2 decodes | -1.31 to +4.71, +2.21, 7 of 8 | -3.11 to +3.99, +2.18, 6 of 8 | +0.40 to +5.36, +2.62, 8 of 8 | -0.62 to +5.56, +4.06, 7 of 8 |
| one block, 1 decode | -3.90 to +2.54, +0.21, 4 of 8 | -4.48 to +2.80, +1.06, 5 of 8 | -1.99 to +3.08, +0.31, 4 of 8 | -1.54 to +4.89, +3.50, 7 of 8 |
| greedy, 1 decode | -2.77 to +3.05, +0.83, 6 of 8 | -4.84 to +2.44, +0.82, 5 of 8 | -0.37 to +3.58, +1.16, 5 of 8 | -0.91 to +5.10, +3.57, 7 of 8 |
| point sampling, 1 decode, nothing shared | -6.35 to -0.68, -2.49, 0 of 8 | -7.03 to -0.16, -1.60, 0 of 8 | -5.75 to -0.68, -2.97, 0 of 8 | -6.20 to +0.08, -1.31, 1 of 8 |
| 32,32 decoder of the two-decoder file: full trilinear, 8 decodes | +3.66 to +11.17, +6.19, 8 of 8 | +0.74 to +6.71, +4.73, 8 of 8 | +5.94 to +13.31, +7.56, 8 of 8 | +0.42 to +6.48, +4.16, 8 of 8 |
| 32,32 decoder of the two-decoder file: two blocks, 2 decodes | -1.58 to +4.41, +1.94, 7 of 8 | -3.35 to +3.70, +1.87, 5 of 8 | +0.13 to +5.15, +2.22, 8 of 8 | -1.05 to +5.04, +3.58, 7 of 8 |
| 32,32 decoder of the two-decoder file: one block, 1 decode | -4.10 to +2.34, +0.02, 4 of 8 | -4.68 to +2.58, +0.83, 5 of 8 | -2.18 to +2.96, +0.14, 4 of 8 | -1.90 to +4.44, +3.15, 6 of 8 |

## Over ASTC with hardware trilinear, eight materials, against the supersampled (ideal) view

Each cell: range, median, and on how many materials of eight we are above ASTC.

| mode (64,64 decoder) | default camera | steep camera | grazing camera | close camera |
|---|---|---|---|---|
| full trilinear, 8 decodes | +1.48 to +3.67, +2.65, 8 of 8 | +1.26 to +5.59, +4.20, 8 of 8 | +1.65 to +3.20, +2.24, 8 of 8 | +0.87 to +4.56, +3.42, 8 of 8 |
| two blocks, 2 decodes | +0.05 to +2.99, +1.98, 8 of 8 | -2.03 to +3.51, +1.62, 7 of 8 | +0.97 to +2.82, +1.79, 8 of 8 | -0.11 to +4.24, +3.22, 7 of 8 |
| one block, 1 decode | -1.42 to +2.12, +1.00, 7 of 8 | -3.20 to +2.63, +0.63, 5 of 8 | +0.10 to +2.17, +1.14, 8 of 8 | -0.74 to +3.76, +2.84, 7 of 8 |
| greedy, 1 decode | -0.91 to +2.18, +1.14, 7 of 8 | -3.58 to +2.19, +0.40, 5 of 8 | +0.36 to +2.23, +1.19, 8 of 8 | -0.34 to +3.89, +2.92, 7 of 8 |
| point sampling, 1 decode, nothing shared | -2.45 to +0.85, -0.30, 3 of 8 | -5.25 to +0.17, -1.52, 2 of 8 | -0.75 to +1.19, -0.00, 4 of 8 | -4.43 to +0.54, -0.62, 2 of 8 |
| 32,32 decoder of the two-decoder file: full trilinear, 8 decodes | +1.28 to +3.53, +2.48, 8 of 8 | +0.88 to +5.27, +3.69, 8 of 8 | +1.49 to +3.03, +1.97, 8 of 8 | +0.49 to +4.19, +3.10, 8 of 8 |
| 32,32 decoder of the two-decoder file: two blocks, 2 decodes | -0.10 to +2.88, +1.83, 7 of 8 | -2.21 to +3.31, +1.41, 6 of 8 | +0.84 to +2.68, +1.61, 8 of 8 | -0.42 to +3.92, +2.91, 7 of 8 |
| 32,32 decoder of the two-decoder file: one block, 1 decode | -1.55 to +2.03, +0.88, 7 of 8 | -3.36 to +2.47, +0.47, 5 of 8 | -0.01 to +2.03, +1.00, 7 of 8 | -1.03 to +3.48, +2.54, 7 of 8 |

## How far each mode is below our own full trilinear (64,64 decoder, trilinear target)

| mode | default camera | steep camera | grazing camera | close camera |
|---|---|---|---|---|
| two blocks, 2 decodes | 3.05 to 12.83 dB, median 4.44 | 1.44 to 9.48 dB, median 2.98 | 4.03 to 15.71 dB, median 6.34 | 0.37 to 5.00 dB, median 0.79 |
| one block, 1 decode | 4.87 to 15.70 dB, median 6.63 | 2.18 to 10.97 dB, median 4.13 | 6.41 to 18.42 dB, median 8.76 | 0.70 to 7.36 dB, median 1.46 |
| greedy, 1 decode | 4.20 to 15.74 dB, median 6.02 | 2.26 to 12.27 dB, median 4.46 | 5.80 to 17.48 dB, median 7.67 | 0.61 to 6.93 dB, median 1.14 |
| point sampling, 1 decode, nothing shared | 7.33 to 19.88 dB, median 9.75 | 3.96 to 15.21 dB, median 6.98 | 9.94 to 22.27 dB, median 11.89 | 4.16 to 15.19 dB, median 5.69 |

Share of magnified pixels (a texel wider than a pixel): default 1%, steep 40%, grazing 0%, close 68%.
Runs: 64,64 decoder r1443 to r1492; two-decoder files r1497 to r1536.
