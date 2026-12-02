# Full mip chain, 2048: codec A (MLP 64,64, 8 channels, shared grids, 4-bit small grids) against ASTC

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.
Chain bpp = all bits of all levels / texels of level 0. Level 0 is 2048x2048, level 5 is 64x64.

## Summary

| material | ours: chain bpp (run) | ours: level 0 dB | cost of the chain on level 0 dB | gain on level 0 at equal chain memory dB (mip 0 only: earlier table) | smallest gain on levels 0 to 5 dB | ASTC chain bpp for our level-0 quality (run) | memory ratio, full chain (mip 0 only) | our worst level against that ASTC chain dB |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 4.57 (r0784) | 34.19 | -0.14 | +5.46 (+4.30) | +5.36 | 11.23 (r0779) | 2.46x (2.09x) | -0.16 |
| acg_tiles101 | 4.57 (r0789) | 40.56 | -0.68 | +7.91 (+6.36) | +7.91 | 11.23 (r0806) | 2.46x (2.48x) | -0.39 |
| acg_ground054 | 4.57 (r0788) | 31.72 | -0.03 | +4.50 (+3.76) | +4.50 | 12.18 (r0803) | 2.67x (2.27x) | -0.20 |
| acg_woodfloor051 | 4.57 (r0786) | 45.08 | -0.03 | +1.78 (+0.64) | +1.78 | 7.05 (r0797) | 1.54x (1.33x) | -0.02 |
| acg_fabric061 | 4.57 (r0791) | 34.18 | -0.31 | +6.18 (+4.97) | -1.99 | 14.28 (r0812) | 3.13x (2.66x) | -4.84 |
| acg_rock035 | 4.57 (r0787) | 31.09 | -0.13 | +6.68 (+5.47) | +6.68 | 13.06 (r0800) | 2.86x (2.43x) | -1.94 |
| acg_bark012 | 4.57 (r0790) | 30.54 | -0.11 | +4.09 (+3.14) | +3.59 | 10.71 (r0809) | 2.35x (1.99x) | -0.25 |
| standin_bricks | 4.57 (r0785) | 33.58 | -0.18 | +1.55 (+0.99) | +1.55 | 7.05 (r0794) | 1.54x (1.43x) | -0.03 |

Level-0 gain at equal chain memory: +1.55 to +7.91 dB, median +4.98. Memory ratio with the full chain: 1.54x to 3.13x, median 2.46x (8 materials).

## PSNR per level (all channels), ours against the ASTC chain of equal memory

| material | codec (chain bpp, run) | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---|---|---|---|---|---|---|
| hutong_wall | ours (4.57, r0784) | 34.19 | 36.56 | 35.12 | 39.74 | 37.17 | 39.89 |
| | ASTC (4.63, r0792) | 28.73 | 27.78 | 28.88 | 30.40 | 31.81 | 33.20 |
| acg_tiles101 | ours (4.57, r0789) | 40.56 | 41.32 | 41.75 | 41.81 | 39.30 | 39.43 |
| | ASTC (4.63, r0804) | 32.64 | 28.54 | 26.24 | 26.09 | 25.69 | 29.10 |
| acg_ground054 | ours (4.57, r0788) | 31.72 | 35.39 | 38.58 | 42.42 | 40.81 | 43.81 |
| | ASTC (4.63, r0801) | 27.23 | 30.13 | 33.16 | 33.28 | 32.12 | 31.96 |
| acg_woodfloor051 | ours (4.57, r0786) | 45.08 | 46.22 | 48.36 | 49.48 | 48.57 | 49.19 |
| | ASTC (4.63, r0795) | 43.30 | 43.26 | 43.33 | 43.18 | 43.34 | 43.46 |
| acg_fabric061 | ours (4.57, r0791) | 34.18 | 36.74 | 38.40 | 40.72 | 42.71 | 43.63 |
| | ASTC (4.63, r0810) | 28.00 | 29.01 | 29.19 | 28.90 | 24.77 | 45.62 |
| acg_rock035 | ours (4.57, r0787) | 31.09 | 33.16 | 32.48 | 36.72 | 33.53 | 38.17 |
| | ASTC (4.63, r0798) | 24.41 | 24.27 | 24.81 | 25.63 | 26.81 | 28.28 |
| acg_bark012 | ours (4.57, r0790) | 30.54 | 32.57 | 31.05 | 35.86 | 32.65 | 37.33 |
| | ASTC (4.63, r0807) | 26.46 | 25.32 | 25.70 | 26.94 | 29.05 | 32.16 |
| standin_bricks | ours (4.57, r0785) | 33.58 | 35.26 | 35.26 | 37.64 | 33.67 | 35.20 |
| | ASTC (4.63, r0793) | 32.03 | 31.42 | 30.93 | 29.87 | 28.41 | 28.50 |
