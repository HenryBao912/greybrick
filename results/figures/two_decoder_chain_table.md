# Full mip chain, 2048: one file with two decoders (64,64 and 16,16), weight 0.3

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR in dB.
Chain bpp = all bits of all levels / texels of level 0. "Alone" = that decoder trained with its own chain file. One seed.

| material | decoder (chain bpp, run) | level 0 | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---|---|---|---|---|---|---|
| hutong_wall | two decoders, big (4.57, r0927) | 34.11 | 36.48 | 34.85 | 40.14 | 36.77 | 39.67 |
| | two decoders, cheap (same file) | 32.74 | 34.91 | 32.48 | 36.92 | 33.12 | 36.66 |
| | big alone (4.57, r0784) | 34.19 | 36.56 | 35.12 | 39.74 | 37.17 | 39.89 |
| | cheap alone (4.54, r0814) | 32.94 | 34.92 | 33.00 | 37.03 | 33.81 | 35.37 |
| | ASTC chain (4.63, r0792) | 28.73 | 27.78 | 28.88 | 30.40 | 31.81 | 33.20 |
| acg_tiles101 | two decoders, big (4.57, r0929) | 40.06 | 40.67 | 40.43 | 40.64 | 38.28 | 38.63 |
| | two decoders, cheap (same file) | 36.51 | 36.55 | 33.67 | 34.00 | 31.65 | 32.79 |
| | big alone (4.57, r0789) | 40.56 | 41.32 | 41.75 | 41.81 | 39.30 | 39.43 |
| | cheap alone (4.54, r0825) | 36.18 | 36.08 | 33.38 | 33.10 | 32.55 | 34.36 |
| | ASTC chain (4.63, r0804) | 32.64 | 28.54 | 26.24 | 26.09 | 25.69 | 29.10 |
| acg_ground054 | two decoders, big (4.57, r0930) | 31.65 | 35.20 | 38.54 | 42.45 | 40.73 | 43.37 |
| | two decoders, cheap (same file) | 30.95 | 34.26 | 37.60 | 40.49 | 38.91 | 40.42 |
| | big alone (4.57, r0788) | 31.72 | 35.39 | 38.58 | 42.42 | 40.81 | 43.81 |
| | cheap alone (4.54, r0824) | 31.17 | 34.71 | 37.94 | 41.26 | 39.42 | 41.74 |
| | ASTC chain (4.63, r0801) | 27.23 | 30.13 | 33.16 | 33.28 | 32.12 | 31.96 |
| acg_woodfloor051 | two decoders, big (4.57, r0931) | 44.97 | 46.23 | 48.59 | 49.97 | 49.17 | 50.08 |
| | two decoders, cheap (same file) | 43.11 | 44.12 | 45.08 | 46.35 | 45.10 | 48.01 |
| | big alone (4.57, r0786) | 45.08 | 46.22 | 48.36 | 49.48 | 48.57 | 49.19 |
| | cheap alone (4.54, r0822) | 43.44 | 44.47 | 46.40 | 46.84 | 47.32 | 48.40 |
| | ASTC chain (4.63, r0795) | 43.30 | 43.26 | 43.33 | 43.18 | 43.34 | 43.46 |
| acg_fabric061 | two decoders, big (4.57, r0932) | 33.99 | 36.85 | 38.11 | 41.48 | 42.45 | 44.17 |
| | two decoders, cheap (same file) | 31.60 | 34.12 | 34.18 | 36.82 | 37.87 | 36.75 |
| | big alone (4.57, r0791) | 34.18 | 36.74 | 38.40 | 40.72 | 42.71 | 43.63 |
| | cheap alone (4.54, r0827) | 31.85 | 34.56 | 35.96 | 37.82 | 35.57 | 38.74 |
| | ASTC chain (4.63, r0810) | 28.00 | 29.01 | 29.19 | 28.90 | 24.77 | 45.62 |
| acg_rock035 | two decoders, big (4.57, r0933) | 31.04 | 33.17 | 32.28 | 37.17 | 33.35 | 38.69 |
| | two decoders, cheap (same file) | 29.61 | 31.58 | 30.40 | 34.17 | 31.75 | 36.07 |
| | big alone (4.57, r0787) | 31.09 | 33.16 | 32.48 | 36.72 | 33.53 | 38.17 |
| | cheap alone (4.54, r0823) | 29.85 | 31.65 | 30.89 | 34.74 | 32.33 | 36.39 |
| | ASTC chain (4.63, r0798) | 24.41 | 24.27 | 24.81 | 25.63 | 26.81 | 28.28 |
| acg_bark012 | two decoders, big (4.57, r0934) | 30.43 | 32.49 | 30.87 | 36.12 | 32.55 | 38.12 |
| | two decoders, cheap (same file) | 29.09 | 30.95 | 28.67 | 33.35 | 29.99 | 34.85 |
| | big alone (4.57, r0790) | 30.54 | 32.57 | 31.05 | 35.86 | 32.65 | 37.33 |
| | cheap alone (4.54, r0826) | 29.36 | 31.28 | 29.27 | 34.08 | 30.22 | 28.38 |
| | ASTC chain (4.63, r0807) | 26.46 | 25.32 | 25.70 | 26.94 | 29.05 | 32.16 |
| standin_bricks | two decoders, big (4.57, r0928) | 33.49 | 35.16 | 35.05 | 37.64 | 33.23 | 35.59 |
| | two decoders, cheap (same file) | 31.50 | 32.75 | 30.89 | 31.74 | 28.55 | 29.65 |
| | big alone (4.57, r0785) | 33.58 | 35.26 | 35.26 | 37.64 | 33.67 | 35.20 |
| | cheap alone (4.54, r0815) | 31.94 | 32.92 | 31.57 | 31.86 | 29.96 | 30.71 |
| | ASTC chain (4.63, r0793) | 32.03 | 31.42 | 30.93 | 29.87 | 28.41 | 28.50 |

## Summary

| material | big, level 0, against big alone | cheap, level 0, against cheap alone | cheap against cheap alone, worst level | mixed over ASTC: level 0 | mixed over ASTC: smallest of levels 1 to 5 | cheap over ASTC: level 0 |
|---|---|---|---|---|---|---|
| hutong_wall | -0.08 | -0.20 | -0.69 | +5.38 | +1.32 | +4.01 |
| acg_tiles101 | -0.50 | +0.33 | -1.57 | +7.42 | +3.69 | +3.87 |
| acg_ground054 | -0.08 | -0.22 | -1.32 | +4.42 | +4.12 | +3.72 |
| acg_woodfloor051 | -0.11 | -0.33 | -2.22 | +1.67 | +0.86 | -0.18 |
| acg_fabric061 | -0.18 | -0.25 | -2.00 | +6.00 | -8.87 | +3.60 |
| acg_rock035 | -0.04 | -0.24 | -0.58 | +6.63 | +4.94 | +5.20 |
| acg_bark012 | -0.11 | -0.28 | -0.73 | +3.98 | +0.94 | +2.63 |
| standin_bricks | -0.09 | -0.43 | -1.41 | +1.46 | -0.04 | -0.52 |

Mixed (big on level 0, cheap on levels 1 to 5) is below the ASTC chain of equal memory on 2 of 48 material and level pairs.
