# Full mip chain, 2048: codec A (MLP 16,16, 8 channels, shared grids, 4-bit small grids) against ASTC

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.
Chain bpp = all bits of all levels / texels of level 0. Level 0 is 2048x2048, level 5 is 64x64.

## Summary

| material | ours: chain bpp (run) | ours: level 0 dB | cost of the chain on level 0 dB | gain on level 0 at equal chain memory dB (mip 0 only: earlier table) | smallest gain on levels 0 to 5 dB | ASTC chain bpp for our level-0 quality (run) | memory ratio, full chain (mip 0 only) | our worst level against that ASTC chain dB |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 4.54 (r0814) | 32.94 | -0.29 | +4.35 (+3.21) | +2.30 | 9.24 (r0828) | 2.04x (1.82x) | -0.11 |
| acg_tiles101 | 4.54 (r0825) | 36.18 | -1.06 | +3.65 (+2.35) | +3.65 | 7.15 (r0836) | 1.58x (1.34x) | -1.70 |
| acg_ground054 | 4.54 (r0824) | 31.17 | -0.23 | +4.22 (+3.40) | +4.22 | 10.71 (r0834) | 2.36x (2.00x) | -0.36 |
| acg_woodfloor051 | 4.54 (r0822) | 43.44 | -0.07 | +0.56 (-0.96) | +0.56 | 5.06 (r0830) | 1.11x (0.95x) | -0.49 |
| acg_fabric061 | 4.54 (r0827) | 31.85 | -0.45 | +4.24 (+2.78) | -6.49 | 9.15 (r0840) | 2.02x (1.89x) | -7.97 |
| acg_rock035 | 4.54 (r0823) | 29.85 | -0.40 | +5.49 (+4.50) | +5.49 | 9.24 (r0832) | 2.04x (1.92x) | -0.12 |
| acg_bark012 | 4.54 (r0826) | 29.36 | -0.55 | +3.32 (+2.40) | -3.51 | 8.63 (r0838) | 1.90x (1.71x) | -5.49 |
| standin_bricks | 4.54 (r0815) | 31.94 | +0.05 | +0.33 (-0.88) | +0.33 | 4.63 (r0793) | 1.02x (0.86x) | -0.09 |

Level-0 gain at equal chain memory: +0.33 to +5.49 dB, median +3.93. Memory ratio with the full chain: 1.02x to 2.36x, median 1.96x (8 materials).

## PSNR per level (all channels), ours against the ASTC chain of equal memory

| material | codec (chain bpp, run) | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---|---|---|---|---|---|---|
| hutong_wall | ours (4.54, r0814) | 32.94 | 34.92 | 33.00 | 37.03 | 33.81 | 35.37 |
| | ASTC (4.11, r0776) | 28.59 | 27.69 | 28.79 | 30.23 | 31.51 | 32.96 |
| acg_tiles101 | ours (4.54, r0825) | 36.18 | 36.08 | 33.38 | 33.10 | 32.55 | 34.36 |
| | ASTC (4.11, r0835) | 32.53 | 28.46 | 26.21 | 26.07 | 25.67 | 29.08 |
| acg_ground054 | ours (4.54, r0824) | 31.17 | 34.71 | 37.94 | 41.26 | 39.42 | 41.74 |
| | ASTC (4.11, r0833) | 26.96 | 29.86 | 32.97 | 33.20 | 32.09 | 31.95 |
| acg_woodfloor051 | ours (4.54, r0822) | 43.44 | 44.47 | 46.40 | 46.84 | 47.32 | 48.40 |
| | ASTC (4.11, r0829) | 42.88 | 42.69 | 42.66 | 42.80 | 43.15 | 43.18 |
| acg_fabric061 | ours (4.54, r0827) | 31.85 | 34.56 | 35.96 | 37.82 | 35.57 | 38.74 |
| | ASTC (4.11, r0839) | 27.61 | 28.55 | 28.85 | 26.92 | 24.29 | 45.23 |
| acg_rock035 | ours (4.54, r0823) | 29.85 | 31.65 | 30.89 | 34.74 | 32.33 | 36.39 |
| | ASTC (4.11, r0831) | 24.35 | 24.20 | 24.73 | 25.54 | 26.73 | 28.18 |
| acg_bark012 | ours (4.54, r0826) | 29.36 | 31.28 | 29.27 | 34.08 | 30.22 | 28.38 |
| | ASTC (4.11, r0837) | 26.05 | 25.03 | 25.45 | 26.70 | 28.79 | 31.89 |
| standin_bricks | ours (4.54, r0815) | 31.94 | 32.92 | 31.57 | 31.86 | 29.96 | 30.71 |
| | ASTC (4.11, r0780) | 31.60 | 31.05 | 30.52 | 29.38 | 27.80 | 27.99 |
