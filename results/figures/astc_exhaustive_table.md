# What changes if ASTC is encoded with -exhaustive, 2048, eight materials

Every published table uses astcenc -thorough. This table re-encodes the rows the headline claims rest on with -exhaustive.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR.

| material | mip 0 only, ASTC at most 4.2 bpp: thorough, exhaustive dB (runs) | our 64,64 over it: thorough, exhaustive | our 32,32 cheap decoder over it: thorough, exhaustive | our 16,16 over it: thorough, exhaustive | memory ratio, mip 0 only: thorough, exhaustive | memory ratio, full chain: thorough, exhaustive |
|---|---|---|---|---|---|---|
| hutong_wall | 30.02, 30.08 (r0481, r1113) | +4.30, +4.25 | +3.79, +3.73 | +3.21, +3.15 | 2.09x, 2.09x | 2.46x, 2.46x |
| acg_tiles101 | 34.88, 35.08 (r0599, r1118) | +6.36, +6.16 | +4.40, +4.21 | +2.35, +2.15 | 2.48x, 2.27x | 2.46x, 2.35x |
| acg_ground054 | 28.00, 28.08 (r0575, r1125) | +3.76, +3.68 | +3.59, +3.51 | +3.40, +3.32 | 2.27x, 2.09x | 2.67x, 2.46x |
| acg_woodfloor051 | 44.47, 45.00 (r0529, r1131) | +0.64, +0.11 | +0.37, -0.15 | -0.96, -1.49 | 1.33x, 1.13x | 1.54x, 1.34x |
| acg_fabric061 | 29.52, 29.65 (r0645, r1136) | +4.97, +4.84 | +3.65, +3.52 | +2.78, +2.65 | 2.66x, 2.66x | 3.13x, 3.13x |
| acg_rock035 | 25.74, 25.82 (r0551, r1141) | +5.47, +5.40 | +4.97, +4.90 | +4.50, +4.43 | 2.43x, 2.43x | 2.86x, 2.86x |
| acg_bark012 | 27.51, 27.57 (r0624, r1147) | +3.14, +3.08 | +2.73, +2.67 | +2.40, +2.34 | 1.99x, 1.99x | 2.35x, 2.35x |
| standin_bricks | 32.76, 32.87 (r0165, r1159) | +0.99, +0.89 | +0.20, +0.09 | -0.88, -0.99 | 1.43x, 1.43x | 1.54x, 1.54x |

64,64 decoder over ASTC at mip 0: thorough +0.64 to +6.36 dB, median +4.03; exhaustive +0.11 to +6.16 dB, median +3.96.

32,32 cheap decoder over ASTC at mip 0: thorough +0.20 to +4.97 dB, median +3.62; exhaustive -0.15 to +4.90 dB, median +3.52.

16,16 decoder over ASTC at mip 0: thorough -0.96 to +4.50 dB, median +2.59; exhaustive -1.49 to +4.43 dB, median +2.50.

Memory ratio, mip 0 only: thorough 1.33x to 2.66x, median 2.18x; exhaustive 1.13x to 2.66x, median 2.09x.

Memory ratio, full chain: thorough 1.54x to 3.13x, median 2.46x; exhaustive 1.34x to 3.13x, median 2.40x.
