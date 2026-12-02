# Decode on load: our chain file decoded once, then re-encoded to ASTC, 2048, eight materials

Ours: the headline chain files (decay 2, seed 0, 64,64 decoder, 4.57 bpp for the whole chain). All-channel PSNR against the uncompressed reference.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. Chain bpp = all bits of all levels / texels of level 0.
(a) ours decoded directly. (b) ours decoded, then ASTC: the transcode. (c) ASTC from the original.

## Part 1. At the ASTC mix of equal chain memory (astcenc -thorough on both sides)

| material | ASTC mix: color normal packed (chain bpp) | level 0: (a) ours (run) | (b) transcode | (c) direct ASTC | (b) minus (c) | (b) minus (c) on levels 1 to 5 | transcode records: thorough, exhaustive |
|---|---|---|---|---|---|---|---|
| hutong_wall | 10x10 10x10 12x12 (4.63) | 33.94 (r1049) | 28.22 | 28.73 | -0.51 | -0.22 to -0.08 | r1439, r1444 |
| acg_tiles101 | 10x10 10x10 12x12 (4.63) | 39.93 (r1051) | 32.29 | 32.64 | -0.36 | -0.08 to -0.01 | r1476, r1486 |
| acg_ground054 | 10x10 10x10 12x12 (4.63) | 31.63 (r1052) | 26.71 | 27.23 | -0.51 | -0.35 to +0.00 | r1495, r1508 |
| acg_woodfloor051 | 10x10 12x12 10x10 (4.63) | 44.99 (r1053) | 42.09 | 43.30 | -1.21 | -0.61 to -0.10 | r1521, r1534 |
| acg_fabric061 | 10x10 10x10 12x12 (4.63) | 33.99 (r1054) | 27.58 | 28.00 | -0.42 | -0.58 to +0.00 | r1541, r1543 |
| acg_rock035 | 10x10 10x10 12x12 (4.63) | 30.88 (r1055) | 24.03 | 24.41 | -0.38 | -0.24 to -0.06 | r1548, r1550 |
| acg_bark012 | 10x10 10x10 12x12 (4.63) | 30.33 (r1056) | 25.75 | 26.46 | -0.71 | -0.26 to -0.08 | r1555, r1557 |
| standin_bricks | 10x10 10x10 12x12 (4.63) | 33.34 (r1050) | 30.85 | 32.03 | -1.18 | -0.55 to -0.10 | r1454, r1466 |

Level 0, transcode against direct ASTC at the same mix: -1.21 to -0.36 dB, median -0.51.

## Part 2. The trade (astcenc -exhaustive on both sides, all 216 mixes)

First: the direct ASTC mix that matches our level 0, and the best transcode that fits in the same runtime memory.

| material | direct ASTC matching ours: mix (chain bpp), dB | best transcode within that memory: dB | transcode below ours |
|---|---|---|---|
| hutong_wall | 8x8 5x5 12x12 (10.71), 33.96 | 31.70 | 2.24 |
| acg_tiles101 | 5x5 10x10 12x12 (9.76), 40.19 | 37.88 | 2.05 |
| acg_ground054 | 8x8 5x5 10x10 (11.23), 31.77 | 29.47 | 2.15 |
| acg_woodfloor051 | 8x8 12x12 10x10 (5.58), 45.00 | 43.08 | 1.92 |
| acg_fabric061 | 6x6 5x5 10x10 (13.33), 34.17 | 31.66 | 2.33 |
| acg_rock035 | 12x12 4x4 12x12 (13.06), 33.12 | 29.28 | 1.60 |
| acg_bark012 | 8x8 6x6 8x8 (10.10), 30.39 | 28.16 | 2.17 |
| standin_bricks | 8x8 8x8 12x12 (6.53), 33.51 | 31.59 | 1.76 |

Transcode below ours at the runtime memory of the matching direct ASTC: 1.60 to 2.33 dB, median 2.10.

Then: a game ships direct ASTC mix D, one of ASTC's efficient mixes. The transcode replaces it if some runtime mix R reaches D's level-0 quality.
Download ratio = chain bpp of D / ours. Runtime cost = chain bpp of R / chain bpp of D. Best download ratio for each cap on the runtime cost:

| material | runtime cost at most 1.00x: download ratio (final quality below ours) | runtime cost at most 1.25x: download ratio (final quality below ours) | runtime cost at most 1.50x: download ratio (final quality below ours) | runtime cost at most 2.00x: download ratio (final quality below ours) |
|---|---|---|---|---|
| hutong_wall | none | 1.54x at 1.01x (3.47 dB) | 1.54x at 1.01x (3.47 dB) | 2.00x at 1.75x (1.19 dB) |
| acg_tiles101 | none | 1.54x at 1.01x (4.58 dB) | 1.54x at 1.01x (4.58 dB) | 2.00x at 1.98x (0.84 dB) |
| acg_ground054 | none | 1.54x at 1.22x (3.05 dB) | 1.57x at 1.44x (2.53 dB) | 2.25x at 1.96x (0.69 dB) |
| acg_woodfloor051 | none | none | 0.79x at 1.41x (2.48 dB) | 1.01x at 1.66x (1.29 dB) |
| acg_fabric061 | none | 1.11x at 1.21x (4.90 dB) | 1.75x at 1.40x (2.92 dB) | 2.46x at 1.98x (0.78 dB) |
| acg_rock035 | none | 1.54x at 1.01x (4.95 dB) | 2.00x at 1.43x (2.53 dB) | 2.00x at 1.43x (2.53 dB) |
| acg_bark012 | none | 1.01x at 1.21x (3.80 dB) | 1.34x at 1.41x (2.60 dB) | 1.80x at 2.00x (1.13 dB) |
| standin_bricks | none | none | none | 1.01x at 1.98x (1.22 dB) |

Runtime cost at most 1.00x: download ratio 0.00x to 0.00x, median 0.00x (0.00x = no mix qualifies).
Runtime cost at most 1.25x: download ratio 0.00x to 1.54x, median 1.33x (0.00x = no mix qualifies).
Runtime cost at most 1.50x: download ratio 0.00x to 2.00x, median 1.54x (0.00x = no mix qualifies).
Runtime cost at most 2.00x: download ratio 1.01x to 2.46x, median 2.00x.

For comparison, our file decoded directly: download ratio and runtime memory ratio 1.22x to 2.92x, median 2.28x (the headline, seed 0), but it needs our decoder at run time.

## Part 3. Encoder effort at load time (the runtime mix of the 1.5x trade; levels 0 to 5, three textures)

Seconds are astcenc on this laptop's CPU, all cores, including starting the process and reading a PNG. -fastest and -fast were timed again on an idle machine (the later records); -thorough and -exhaustive were timed while another job was running.

| material | runtime mix | level 0 dB: -fastest, -fast, -thorough, -exhaustive | encode seconds: -fastest, -fast, -thorough, -exhaustive |
|---|---|---|---|
| hutong_wall | 12x12 6x6 12x12 | 29.69, 29.98, 30.54, 30.58 | 0.5, 0.7, 3.2, 23.0 |
| acg_tiles101 | 6x6 12x12 12x12 | 34.69, 35.16, 36.53, 36.68 | 0.4, 0.4, 2.0, 19.1 |
| acg_ground054 | 10x10 5x5 10x10 | 28.47, 28.59, 29.09, 29.12 | 0.7, 0.9, 4.2, 21.6 |
| acg_woodfloor051 | 8x8 12x12 12x12 | 36.82, 36.83, 42.41, 42.92 | 0.3, 0.3, 1.2, 29.5 |
| acg_fabric061 | 8x8 5x5 10x10 | 30.01, 30.18, 31.15, 31.20 | 0.7, 1.0, 4.3, 18.9 |
| acg_rock035 | 12x12 4x4 12x12 | 28.72, 28.77, 29.26, 29.28 | 0.6, 0.9, 3.2, 24.8 |
| acg_bark012 | 8x8 6x6 12x12 | 27.20, 27.39, 27.86, 27.89 | 0.7, 1.0, 4.5, 22.4 |
| standin_bricks | 8x8 8x8 12x12 | 30.68, 30.74, 31.54, 31.59 | 0.5, 0.6, 4.6, 25.5 |

Decoding levels 0 to 5 before the encode: 0.5 to 0.9 s in PyTorch on the CPU (median 0.7 s). In the shader the same 5.6 million texels take about 18 ms with the 64,64 decoder (3.2 ns per texel, r1431), so the ASTC encode is the load-time cost, not our decode.
Smallest runtime cost at which the transcode replaces any efficient direct mix: 1.01x, 1.01x, 1.15x, 1.41x, 1.09x, 1.01x, 1.15x, 1.56x. It is never below 1.00x: the transcode cannot use less runtime memory than direct ASTC of the same quality.

-fastest against -exhaustive at load time: 0.56 to 6.10 dB lower, median 0.90. Median encode time: 0.6, 0.8, 3.7, 22.7 s.
