# Stochastic filtering in the plane view: one decode per pixel per frame, N frames averaged, 2048, full chain (decay 2)

All-channel PSNR against the trilinear view of the reference. Hutong wall: downsampled from an 8K source; others: ambientCG 2K files as shipped.
Our 64,64 decoder, the headline chain files (seed 0). ASTC: hardware trilinear, -thorough, the chain of equal memory.
"Reference, N=1" is the same random sampling applied to the uncompressed texture: the noise of the sampling alone.

Sampling: a low-discrepancy sequence per pixel (R3). The last column is plain independent random sampling.

| material | ours, N = 1, 2, 4, 8, 16, 32 frames (run) | ours with full trilinear (8 decodes) | ASTC with hardware trilinear | frames needed to pass ASTC | uncompressed reference, N = 1, 16 | ours with independent random sampling, N = 8, 16 (run) |
|---|---|---|---|---|---|---|
| hutong_wall | 29.89, 33.87, 36.76, 39.11, 40.33, 41.20 (r1335) | 42.16 | 34.09 | 4 | 29.89, 44.61 | 37.42, 39.17 (r1330) |
| acg_tiles101 | 24.42, 28.83, 32.38, 35.72, 38.15, 40.78 (r1340) | 47.05 | 32.90 | 8 | 24.46, 38.76 | 33.30, 36.13 (r1332) |
| acg_ground054 | 31.80, 35.21, 37.62, 39.27, 40.05, 40.57 (r1341) | 41.10 | 35.68 | 4 | 31.78, 46.17 | 38.22, 39.42 (r1333) |
| acg_woodfloor051 | 37.98, 42.39, 45.41, 48.53, 50.09, 50.99 (r1343) | 52.03 | 46.96 | 8 | 38.11, 54.47 | 45.95, 48.00 (r1334) |
| acg_fabric061 | 27.65, 31.66, 34.86, 37.72, 39.43, 40.95 (r1345) | 42.94 | 34.12 | 4 | 27.68, 41.89 | 35.87, 38.10 (r1336) |
| acg_rock035 | 26.64, 30.36, 33.23, 35.37, 36.54, 37.44 (r1346) | 38.43 | 29.61 | 2 | 26.65, 40.74 | 34.03, 35.69 (r1337) |
| acg_bark012 | 26.66, 30.22, 32.96, 34.64, 35.60, 36.42 (r1348) | 37.35 | 30.98 | 4 | 26.71, 40.08 | 33.65, 35.12 (r1339) |
| standin_bricks | 28.76, 32.65, 35.21, 37.38, 38.33, 38.92 (r1338) | 39.53 | 34.24 | 4 | 28.93, 44.22 | 35.79, 37.27 (r1331) |

N = 1: -22.63 to -9.30 dB against our full trilinear (median -12.03); -8.98 to -2.96 dB against ASTC with hardware trilinear (median -4.90), above ASTC on 0 of 8.

N = 4: -14.67 to -3.48 dB against our full trilinear (median -5.30); -1.55 to +3.62 dB against ASTC with hardware trilinear (median +1.46), above ASTC on 6 of 8.

N = 8: -11.33 to -1.82 dB against our full trilinear (median -3.06); +1.57 to +5.77 dB against ASTC with hardware trilinear (median +3.60), above ASTC on 8 of 8.

N = 16: -8.90 to -1.05 dB against our full trilinear (median -1.86); +3.13 to +6.93 dB against ASTC with hardware trilinear (median +4.93), above ASTC on 8 of 8.

N = 32: -6.27 to -0.52 dB against our full trilinear (median -0.98); +4.02 to +7.89 dB against ASTC with hardware trilinear (median +6.14), above ASTC on 8 of 8.

## The cheap decoders of the two-decoder files

| material, file | cheap decoder | N = 1, 2, 4, 8, 16, 32 frames (run) | with full trilinear |
|---|---|---|---|
| hutong_wall, decay 4 | 16,16 | 30.02, 33.46, 35.75, 37.28, 37.97, 38.40 (r1350) | 38.82 |
| hutong_wall, decay 2 | 32,32 | 29.97, 33.81, 36.49, 38.55, 39.55, 40.23 (r1351) | 40.95 |
| standin_bricks, decay 4 | 16,16 | 28.31, 31.19, 32.88, 33.95, 34.34, 34.54 (r1352) | 34.73 |
| standin_bricks, decay 2 | 32,32 | 28.67, 32.29, 34.57, 36.34, 37.07, 37.48 (r1353) | 37.90 |
