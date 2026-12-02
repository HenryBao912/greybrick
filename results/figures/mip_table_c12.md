# Full mip chain, 2048: codec A (MLP 64,64, 12 channels, shared grids, 4-bit small grids) against ASTC

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.
Chain bpp = all bits of all levels / texels of level 0. Level 0 is 2048x2048, level 5 is 64x64.

## Summary

| material | ours: chain bpp (run) | ours: level 0 dB | cost of the chain on level 0 dB | gain on level 0 at equal chain memory dB (mip 0 only: earlier table) | smallest gain on levels 0 to 5 dB | ASTC chain bpp for our level-0 quality (run) | memory ratio, full chain (mip 0 only) | our worst level against that ASTC chain dB |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 6.84 (r0846) | 36.36 | -0.09 | +6.14 (+4.12) | +6.14 | 16.00 (r0848) | 2.34x (1.99x) | -0.69 |
| standin_bricks | 6.84 (r0849) | 35.63 | -0.24 | +2.24 (+1.84) | +2.24 | 11.23 (r0851) | 1.64x (1.40x) | -0.11 |

Level-0 gain at equal chain memory: +2.24 to +6.14 dB, median +4.19. Memory ratio with the full chain: 1.64x to 2.34x, median 1.99x (2 materials).

## PSNR per level (all channels), ours against the ASTC chain of equal memory

| material | codec (chain bpp, run) | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---|---|---|---|---|---|---|
| hutong_wall | ours (6.84, r0846) | 36.36 | 38.29 | 37.79 | 41.78 | 40.27 | 42.05 |
| | ASTC (6.53, r0847) | 30.22 | 28.92 | 29.86 | 31.26 | 32.56 | 33.71 |
| standin_bricks | ours (6.84, r0849) | 35.63 | 37.02 | 37.08 | 39.25 | 34.98 | 36.24 |
| | ASTC (6.53, r0850) | 33.39 | 32.57 | 31.94 | 31.00 | 29.59 | 29.32 |
