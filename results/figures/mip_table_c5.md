# Full mip chain, 2048: codec A (MLP 64,64, 5 channels, shared grids, 4-bit small grids) against ASTC

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.
Chain bpp = all bits of all levels / texels of level 0. Level 0 is 2048x2048, level 5 is 64x64.

## Summary

| material | ours: chain bpp (run) | ours: level 0 dB | cost of the chain on level 0 dB | gain on level 0 at equal chain memory dB (mip 0 only: earlier table) | smallest gain on levels 0 to 5 dB | ASTC chain bpp for our level-0 quality (run) | memory ratio, full chain (mip 0 only) | our worst level against that ASTC chain dB |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 2.86 (r0817) | 31.86 | -0.22 | +4.16 (+4.38) | +3.21 | 7.68 (r0819) | 2.68x (2.43x) | -0.18 |
| standin_bricks | 2.86 (r0820) | 31.25 | -0.13 | +0.16 (+0.29) | +0.16 | 4.11 (r0780) | 1.43x (1.21x) | -0.35 |

Level-0 gain at equal chain memory: +0.16 to +4.16 dB, median +2.16. Memory ratio with the full chain: 1.43x to 2.68x, median 2.06x (2 materials).

## PSNR per level (all channels), ours against the ASTC chain of equal memory

| material | codec (chain bpp, run) | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---|---|---|---|---|---|---|
| hutong_wall | ours (2.86, r0817) | 31.86 | 34.31 | 32.39 | 37.54 | 34.46 | 38.63 |
| | ASTC (3.58, r0818) | 27.70 | 27.02 | 28.24 | 29.78 | 31.24 | 32.85 |
| standin_bricks | ours (2.86, r0820) | 31.25 | 32.76 | 32.84 | 35.33 | 31.96 | 33.64 |
| | ASTC (3.58, r0821) | 31.09 | 30.60 | 30.06 | 28.98 | 27.67 | 27.94 |
