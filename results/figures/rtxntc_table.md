# RTXNTC against ASTC -exhaustive and codec A, full mip chain, 2048

RTXNTC: LibNTC version: 0.10.1 HEAD-a8dca62 | Tools version:  main-8311b54, on NVIDIA GeForce RTX 4080, 100000 training steps, seeds 1. Decode: Vulkan, no dithering.
Mip levels: our reference chain (the rule of ntc.mips.build_mips), all 12 levels given to ntc-cli.
All three methods are scored by `ntc.metrics.evaluate` against the same reference chain. All-channel PSNR. Chain bpp = all bits of all levels / texels of level 0.
ASTC: astcenc -exhaustive, the best mix of the five texture layouts of P18 (`results/figures/astc_layouts_table.md`).
Runs: `results/rtxntc_runs.jsonl` (48 records, 8 materials). Rules: the docstring of `scripts/rtxntc_report.py`.

## At codec A's memory

| material | chain bpp | ASTC -exhaustive level 0 | RTXNTC level 0, interpolated | codec A level 0, mean of 3 seeds | codec A minus RTXNTC | the same against the best measured RTXNTC run at or under this memory | levels 0 to 5 where codec A is above RTXNTC | RTXNTC memory for codec A's level-0 quality | better |
|---|---|---|---|---|---|---|---|---|---|
| hutong_wall | 4.57 | 29.37 | 33.38 | 33.95 | +0.57 | +1.13 (32.82 dB at 4.03 bpp) | 5 of 6 | 1.12x (5.10 bpp) | codec A |
| acg_tiles101 | 4.57 | 34.08 | 41.90 | 39.95 | -1.94 | -1.50 (41.45 dB at 4.03 bpp) | 4 of 6 | 0.64x (2.92 bpp) | RTXNTC |
| acg_ground054 | 4.57 | 27.78 | 30.26 | 31.61 | +1.34 | +1.86 (29.75 dB at 4.03 bpp) | 5 of 6 | 1.34x (6.12 bpp) | codec A |
| acg_woodfloor051 | 4.57 | 43.81 | 46.80 | 44.92 | -1.88 | -1.38 (46.30 dB at 4.03 bpp) | 3 of 6 | 0.65x (2.98 bpp) | RTXNTC |
| acg_fabric061 | 4.57 | 28.59 | 33.57 | 33.93 | +0.35 | +0.74 (33.19 dB at 4.03 bpp) | 6 of 6 | 1.11x (5.05 bpp) | codec A |
| acg_rock035 | 4.57 | 25.29 | 29.73 | 30.91 | +1.18 | +2.00 (28.91 dB at 4.03 bpp) | 5 of 6 | 1.17x (5.33 bpp) | codec A |
| acg_bark012 | 4.57 | 26.57 | 29.81 | 30.33 | +0.53 | +0.99 (29.34 dB at 4.03 bpp) | 4 of 6 | 1.13x (5.17 bpp) | codec A |
| standin_bricks | 4.57 | 32.17 | 34.53 | 33.31 | -1.22 | -0.76 (34.07 dB at 4.03 bpp) | 2 of 6 | 0.73x (3.34 bpp) | RTXNTC |

## Summary

At equal chain memory, level 0, 8 materials: codec A better on 5, RTXNTC better on 3, level (under 0.2 dB) on 0.
Codec A minus RTXNTC: -1.94 to +1.34 dB, median +0.44, mean -0.13.
The numbers above use the first RTXNTC runs, decoded with its FP8 weights. The runs were made again and each new file was scored with both weight sets (`results/rtxntc_int8_runs.jsonl`, 48 runs). INT8 minus FP8 at level 0, same file: -0.02 to +0.56 dB, median +0.10, mean +0.13.
New runs, FP8 weights: codec A minus RTXNTC -2.02 to +1.33 dB, median +0.44, mean -0.15; codec A better on 5, RTXNTC better on 3, level on 0.
New runs, INT8 weights (a scored decode): codec A minus RTXNTC -2.48 to +1.23 dB, median +0.32, mean -0.31; codec A better on 5, RTXNTC better on 3, level on 0. RTXNTC memory for codec A's level-0 quality: 0.60x to 1.30x, median 1.08x, mean 0.96x.
RTXNTC memory for codec A's level-0 quality: 0.64x to 1.34x, median 1.11x, mean 0.99x (above 1 means RTXNTC needs more).
**RTXNTC wins on: acg_tiles101, acg_woodfloor051, standin_bricks.**

## At codec A's memory, RTXNTC with each of its two weight sets (the runs made again)

| material | codec A level 0 | RTXNTC, first runs, FP8 | RTXNTC, new runs, FP8 | RTXNTC, new runs, INT8 | codec A minus RTXNTC INT8 | levels 0 to 5 where codec A is above RTXNTC INT8 | RTXNTC INT8 memory for codec A's level-0 quality | better, against INT8 |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 33.95 | 33.38 | 33.41 | 33.61 | +0.34 | 4 of 6 | 1.07x | codec A |
| acg_tiles101 | 39.95 | 41.90 | 41.98 | 42.43 | -2.48 | 4 of 6 | 0.60x | RTXNTC |
| acg_ground054 | 31.61 | 30.26 | 30.28 | 30.38 | +1.23 | 5 of 6 | 1.30x | codec A |
| acg_woodfloor051 | 44.92 | 46.80 | 46.85 | 46.94 | -2.02 | 3 of 6 | 0.63x | RTXNTC |
| acg_fabric061 | 33.93 | 33.57 | 33.59 | 33.63 | +0.29 | 6 of 6 | 1.09x | codec A |
| acg_rock035 | 30.91 | 29.73 | 29.72 | 29.85 | +1.06 | 5 of 6 | 1.15x | codec A |
| acg_bark012 | 30.33 | 29.81 | 29.79 | 29.88 | +0.46 | 4 of 6 | 1.11x | codec A |
| standin_bricks | 33.31 | 34.53 | 34.51 | 34.65 | -1.34 | 2 of 6 | 0.71x | RTXNTC |

## RTXNTC against ASTC -exhaustive, every rate that was run

| material | rate asked | chain bpp | level 0 dB (runs) | level 0 over ASTC at equal chain memory | memory ratio at equal level-0 quality | levels 0 to 5 above ASTC | PSNR levels 1 to 5 |
|---|---|---|---|---|---|---|---|
| hutong_wall | 1.67 | 1.81 | 29.41 (n0002) | ASTC has no mix this small | 2.80x |  | 32.59  33.10  32.54  42.55  43.35 |
| hutong_wall | 2.5 | 2.70 | 31.09 (n0003) | +3.95 | 2.40x | 6 | 34.89  33.76  37.55  38.94  34.83 |
| hutong_wall | 3.75 | 4.03 | 32.82 (n0004) | +3.78 | 2.27x | 6 | 36.64  35.12  40.18  41.53  38.38 |
| hutong_wall | 5 | 5.37 | 34.23 (n0005) | +4.28 | 2.09x | 6 | 37.74  35.70  42.53  43.73  41.69 |
| hutong_wall | 6.67 | 7.13 | 35.94 (n0006) | +4.04 | 2.11x | 6 | 38.57  36.56  44.79  46.13  43.70 |
| hutong_wall | 10 | 10.70 | 38.93 (n0007) | +4.84 | 1.89x | 6 | 40.29  40.28  47.66  48.42  47.29 |
| acg_tiles101 | 1.67 | 1.81 | 36.44 (n0008) | ASTC has no mix this small | 3.30x |  | 37.64  35.94  34.72  37.77  40.12 |
| acg_tiles101 | 2.5 | 2.70 | 39.67 (n0009) | +9.53 | 3.42x | 6 | 41.42  40.25  39.71  39.71  38.94 |
| acg_tiles101 | 3.75 | 4.03 | 41.45 (n0010) | +7.96 | 3.02x | 6 | 43.05  42.10  41.76  42.02  38.55 |
| acg_tiles101 | 5 | 5.37 | 42.56 (n0011) | +7.60 | 2.80x | 6 | 44.36  43.22  42.80  42.99  41.15 |
| acg_tiles101 | 6.67 | 7.13 | 43.20 (n0012) | +4.97 | 2.24x | 6 | 44.40  43.59  43.70  43.34  43.36 |
| acg_tiles101 | 10 | 10.70 | 46.28 (n0013) | +5.35 | 2.08x | 6 | 48.02  47.10  48.26  47.53  46.37 |
| acg_ground054 | 1.67 | 1.81 | 27.32 (n0014) | ASTC has no mix this small | 2.14x |  | 32.17  35.02  36.86  44.02  45.78 |
| acg_ground054 | 2.5 | 2.70 | 28.45 (n0015) | +2.06 | 2.21x | 6 | 33.44  35.45  40.21  41.71  39.01 |
| acg_ground054 | 3.75 | 4.03 | 29.75 (n0016) | +2.32 | 1.84x | 6 | 34.74  35.62  41.65  43.14  40.66 |
| acg_ground054 | 5 | 5.37 | 31.04 (n0017) | +2.80 | 1.77x | 6 | 35.33  35.79  42.81  45.01  42.13 |
| acg_ground054 | 6.67 | 7.13 | 32.36 (n0018) | +3.22 | 1.63x | 6 | 34.80  36.07  43.96  46.01  43.16 |
| acg_ground054 | 10 | 10.70 | 35.58 (n0019) | +3.94 | 1.64x | 6 | 37.59  38.73  46.42  46.92  46.01 |
| acg_woodfloor051 | 1.67 | 1.81 | 42.90 (n0020) | ASTC has no mix this small | 2.14x |  | 44.84  44.58  43.05  49.49  50.74 |
| acg_woodfloor051 | 2.5 | 2.70 | 44.56 (n0021) | +3.04 | 1.87x | 6 | 46.83  45.79  48.28  49.72  47.25 |
| acg_woodfloor051 | 3.75 | 4.03 | 46.30 (n0022) | +3.14 | 1.77x | 6 | 48.69  47.42  50.67  51.79  50.82 |
| acg_woodfloor051 | 5 | 5.37 | 47.56 (n0023) | +2.68 | 1.70x | 6 | 49.73  48.51  52.02  52.98  52.14 |
| acg_woodfloor051 | 6.67 | 7.13 | 48.34 (n0024) | +1.75 | 1.44x | 6 | 49.63  48.38  52.92  53.51  53.38 |
| acg_woodfloor051 | 10 | 10.70 | 50.52 (n0025) | +2.02 | 1.50x | 6 | 51.49  51.14  55.09  54.98  54.74 |
| acg_fabric061 | 1.67 | 1.81 | 29.72 (n0026) | ASTC has no mix this small | 3.38x |  | 33.19  34.60  36.69  37.45  40.67 |
| acg_fabric061 | 2.5 | 2.70 | 31.78 (n0027) | +5.72 | 3.19x | 5 | 35.37  35.94  39.18  42.01  41.93 |
| acg_fabric061 | 3.75 | 4.03 | 33.19 (n0028) | +5.11 | 2.78x | 5 | 36.39  36.61  40.42  42.30  42.01 |
| acg_fabric061 | 5 | 5.37 | 34.16 (n0029) | +4.85 | 2.48x | 5 | 37.36  36.92  41.49  43.15  43.56 |
| acg_fabric061 | 6.67 | 7.13 | 35.13 (n0030) | +4.35 | 2.00x | 5 | 36.91  36.91  41.62  43.35  44.91 |
| acg_fabric061 | 10 | 10.70 | 38.18 (n0031) | +5.36 | 1.89x | 6 | 39.97  39.19  46.65  46.57  47.39 |
| acg_rock035 | 1.67 | 1.81 | 25.47 (n0032) | ASTC has no mix this small | 2.80x |  | 29.21  29.75  29.25  38.64  40.39 |
| acg_rock035 | 2.5 | 2.70 | 27.07 (n0033) | +3.91 | 2.21x | 6 | 31.25  29.96  33.81  35.87  34.84 |
| acg_rock035 | 3.75 | 4.03 | 28.91 (n0034) | +3.72 | 1.99x | 6 | 32.98  31.12  36.18  38.02  37.12 |
| acg_rock035 | 5 | 5.37 | 30.97 (n0035) | +5.22 | 2.21x | 6 | 34.49  32.80  38.23  39.83  39.35 |
| acg_rock035 | 6.67 | 7.13 | 32.02 (n0036) | +3.98 | 1.74x | 6 | 33.87  33.28  39.52  41.53  40.31 |
| acg_rock035 | 10 | 10.70 | 35.84 (n0037) | +5.32 | 2.44x | 6 | 37.43  36.99  43.57  44.16  44.33 |
| acg_bark012 | 1.67 | 1.81 | 26.00 (n0038) | ASTC has no mix this small | 2.27x |  | 29.00  29.97  28.90  38.36  39.10 |
| acg_bark012 | 2.5 | 2.70 | 27.37 (n0039) | +3.14 | 2.07x | 6 | 30.92  30.12  32.26  34.78  34.56 |
| acg_bark012 | 3.75 | 4.03 | 29.34 (n0040) | +3.57 | 2.14x | 6 | 33.17  30.98  35.20  36.98  37.09 |
| acg_bark012 | 5 | 5.37 | 30.51 (n0041) | +3.41 | 1.99x | 6 | 33.99  31.74  36.62  38.82  38.41 |
| acg_bark012 | 6.67 | 7.13 | 32.19 (n0042) | +3.77 | 1.80x | 6 | 34.64  32.90  38.67  40.56  40.23 |
| acg_bark012 | 10 | 10.70 | 35.19 (n0043) | +4.22 | 1.80x | 6 | 36.26  36.46  42.84  43.55  43.94 |
| standin_bricks | 1.67 | 1.81 | 31.59 (n0044) | ASTC has no mix this small | 2.27x |  | 34.87  35.93  34.14  39.87  39.84 |
| standin_bricks | 2.5 | 2.70 | 32.62 (n0045) | +2.41 | 2.07x | 6 | 36.09  34.91  35.59  37.24  30.82 |
| standin_bricks | 3.75 | 4.03 | 34.07 (n0001) | +2.68 | 2.03x | 6 | 37.69  36.26  38.04  39.50  34.56 |
| standin_bricks | 5 | 5.37 | 35.23 (n0046) | +2.74 | 1.88x | 6 | 38.70  37.06  39.70  40.85  35.88 |
| standin_bricks | 6.67 | 7.13 | 36.24 (n0047) | +2.48 | 1.71x | 6 | 39.29  38.20  41.59  42.42  38.36 |
| standin_bricks | 10 | 10.70 | 38.27 (n0048) | +2.42 | 1.53x | 6 | 40.28  39.85  43.80  43.25  40.28 |

What is not equal between the methods: RTXNTC groups mip levels and samples them in training in its own way; its
training length is its default and was not tuned; codec A's recipe was chosen with these materials in view. The interpolated
column is a straight line between two measured rates, not a run.
