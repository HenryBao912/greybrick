# P43, the cost part: level 0 only, and the price of a far tile

Made by `scripts/p43_cost.py` from files and records. No training, no new encode, no GPU. 1 MB = 10^6 bytes, a cached tile = 34,848 bytes, as in docs/engine-summary.md.

- File: level 0 only is 2,113,840 bytes for v3c, 13.7% less than the whole file (4.032 against 4.672 bpp).
- Basis / v3c at the same level-0 PSNR, median of eight: 2.09 whole chains; 1.81 both level 0 only; 2.43 Basis whole against v3c level 0. AVIF / v3c, both level 0: 0.90.
- One tile on the iPhone 17 Pro Max from level 0: level 2 0.86 ms, level 3 3.45 ms, level 4 13.8 ms (its own level: 0.054 ms). A 120 Hz frame is 8.33 ms.
- Slowest frame of the three moves on the iPhone 17 Pro Max (decode only, computed): own levels 1.7 ms; made from level 0 37.6 ms; from level 1 10.5 ms; levels 2 and up resident 1.4 ms.
- GPU bytes per material: full file 2.693 MB; level 0 only with r = 5 2.358 MB, r = 4 2.489 MB, r = 3 3.013 MB, r = 2 5.110 MB.
- All times are arithmetic on the measured decode time of level 0. The filter is not measured. Nothing ran in an engine.

## 1. File size

Bytes of each pair of grids. The same for all eight materials. v3c: from the files of the eight folders; v3sc: from the configs of c0524, c0527, c0530, c0531, c0532, c0533, c0534, c0535 (header not included; header.json of v3c is 1128 to 1143 bytes).

| part | v3c layer 0 | v3c layer 1 | v3sc layer 0 | v3sc layer 1 |
|---|---|---|---|---|
| levels 0-1 | 1,572,864 | 524,288 | 1,572,864 | 524,288 |
| levels 2-3 | 196,608 | 65,536 | 196,608 | 65,536 |
| levels 4-5 | 49,152 | 4,096 | 49,152 | 4,096 |
| levels 6-7 | 3,072 | 256 | 3,072 | 256 |
| levels 8-9 | 192 | 16 | 192 | 16 |
| levels 10-11 | 12 | 4 | 12 | 4 |
| near decoder | 16,688 |  | 10,208 |  |
| far decoder | 16,688 |  | 16,688 |  |

| kept | v3c bytes | of full | bpp | v3sc bytes | of full | bpp |
|---|---|---|---|---|---|---|
| full (pairs 0-5, both decoders) | 2,449,472 | 100.0% | 4.672 | 2,442,992 | 100.0% | 4.660 |
| pairs 0-4, both decoders | 2,449,456 | 100.0% | 4.672 | 2,442,976 | 100.0% | 4.660 |
| pairs 0-3, both decoders | 2,449,248 | 100.0% | 4.672 | 2,442,768 | 100.0% | 4.659 |
| pairs 0-2, both decoders | 2,445,920 | 99.9% | 4.665 | 2,439,440 | 99.9% | 4.653 |
| pairs 0-1, both decoders | 2,392,672 | 97.7% | 4.564 | 2,386,192 | 97.7% | 4.551 |
| level 0 only (pair 0, near decoder) | 2,113,840 | 86.3% | 4.032 | 2,107,360 | 86.3% | 4.019 |

bpp = bits of the file per texel of level 0.

## 2. Basis and AVIF when v3c stores level 0 only

Rival bytes for the level-0 PSNR of the v3c file, divided by the v3c bytes. Above 1: v3c is smaller. v3c level 0 only is 2,113,840 bytes.

| material | Basis whole / v3c whole (anchor) | Basis level 0 / v3c level 0 | Basis whole / v3c level 0 | AVIF level 0 / v3c level 0 |
|---|---|---|---|---|
| Hutong wall | 2.33 | 2.02 | 2.70 | 0.78 |
| Tiles101 | 1.87 | 1.57 | 2.17 | 0.50 |
| Ground054 | 1.88 | 1.63 | 2.18 | 1.19 |
| Woodfloor051 | 1.43 | 1.24 | 1.66 | 0.45 |
| Fabric061 | 2.75 | 2.41 | 3.19 | 1.31 |
| Rock035 | 2.23 | 1.94 | 2.59 | 1.26 |
| Bark012 | 2.24 | 1.94 | 2.60 | 1.01 |
| Bricks059 | 1.95 | 1.68 | 2.26 | 0.64 |
| **median** | **2.09** | **1.81** | **2.43** | **0.90** |
| above 1 | 8 of 8 | 8 of 8 | 8 of 8 | 4 of 8 |

- Basis bytes are the sizes of the .ktx2 files, container headers included, one file per texture and level (so level 0 only pays one header per texture). The v3c bytes here do not include header.json, as in P37.
- Basis whole chain against v3c level 0 is a real case: Basis gives ASTC blocks, and a device cannot make ASTC mips without a decode, a filter and a new encode.
- AVIF: copied from `results/avif_report.json` (key v3c_level0_only); there header.json is counted on the v3c side.

## 3. One far tile (64x64 with a 1-texel border, 66x66) on demand

Time per texel from the measured time of every texel of level 0 at 2048x2048, half precision, mean of two run orders: M5 Pro v3c 11.27 ms (r2468, r2524); M5 Pro v3sc 6.81 ms (r2476, r2516); iPhone 17 Pro Max v3c 51.87 ms (r2551, r2566); iPhone 17 Pro Max v3sc 31.12 ms (r2554, r2563). The time of the 2x2 filter and of the normal's new length is NOT measured and is not in these numbers. At 120 Hz a frame has 8.33 ms for everything.

Texels to decode for one tile:

| level | own | made from level 0 | made from level 1 |
|---|---|---|---|
| 1 | 4,356 | 17,424 | 4,356 |
| 2 | 4,356 | 69,696 | 17,424 |
| 3 | 4,356 | 278,784 | 69,696 |
| 4 | 4,356 | 1,115,136 | 278,784 |
| 5 | 4,096 | 4,194,304 | 1,048,576 |

v3c, ms for one tile:

| level | M5 own | M5 from 0 | M5 from 1 | iPhone own | iPhone from 0 | iPhone from 1 |
|---|---|---|---|---|---|---|
| 1 | 0.012 | 0.047 | 0.012 | 0.054 | 0.215 | 0.054 |
| 2 | 0.012 | 0.187 | 0.047 | 0.054 | 0.862 | 0.215 |
| 3 | 0.012 | 0.749 | 0.187 | 0.054 | 3.45 | 0.862 |
| 4 | 0.012 | 3.00 | 0.749 | 0.054 | 13.79 | 3.45 |
| 5 | 0.011 | 11.27 | 2.82 | 0.051 | 51.87 | 12.97 |

v3sc, ms for one tile:

| level | M5 own | M5 from 0 | M5 from 1 | iPhone own | iPhone from 0 | iPhone from 1 |
|---|---|---|---|---|---|---|
| 1 | 0.007 | 0.028 | 0.007 | 0.032 | 0.129 | 0.032 |
| 2 | 0.012 | 0.113 | 0.028 | 0.054 | 0.517 | 0.129 |
| 3 | 0.012 | 0.452 | 0.113 | 0.054 | 2.07 | 0.517 |
| 4 | 0.012 | 1.81 | 0.452 | 0.054 | 8.27 | 2.07 |
| 5 | 0.011 | 6.81 | 1.70 | 0.051 | 31.12 | 7.78 |

Level 1 needs no making: it is in pair 0 and is decoded directly (the "own" column). Level 5 from level 0 is the whole level 0. v3sc "own" at levels 2 and up uses its far decoder, which has the size of v3c's, so the v3c time per texel is used there (an estimate).

## 4. Small levels kept in memory, made one time at load (v3c)

Levels r and smaller as plain 8-bit texels, 8 bytes per texel. The cache design keeps levels 5 and up in 7 slots of 34,848 bytes per material for both files (243,936 bytes), so for a level-0 file a material takes: file 2,113,840 + those slots + plain levels r to 4. r = 6 is the same as r = 5, because level 5 is in the cache already. In every case the level-0 file drops 335,632 bytes of grids and far decoder.

| case | plain levels r and smaller, bytes | resident above the file, bytes | GPU MB per material | against full | tiles still made on demand, levels |
|---|---|---|---|---|---|
| full file | - | 243,936 | 2.693 | +0.000 | none |
| level 0 only, r = 1 | 11,184,808 | 11,385,056 | 13.499 | +10.805 | none |
| level 0 only, r = 2 | 2,796,200 | 2,996,448 | 5.110 | +2.417 | none |
| level 0 only, r = 3 | 699,048 | 899,296 | 3.013 | +0.320 | 2 |
| level 0 only, r = 4 | 174,760 | 375,008 | 2.489 | -0.205 | 2 to 3 |
| level 0 only, r = 5 | 43,688 | 243,936 | 2.358 | -0.336 | 2 to 4 |
| level 0 only, r = 6 | 10,920 | 243,936 | 2.358 | -0.336 | 2 to 4 |

Total GPU MB with a cache of 628 tiles (21.88 MB; page table and feedback picture not counted):

| case | 8 materials | 16 materials | 32 materials | 64 materials |
|---|---|---|---|---|
| full file | 43.4 | 65.0 | 108.1 | 194.3 |
| level 0 only, r = 1 | 129.9 | 237.9 | 453.8 | 885.8 |
| level 0 only, r = 2 | 62.8 | 103.6 | 185.4 | 348.9 |
| level 0 only, r = 3 | 46.0 | 70.1 | 118.3 | 214.7 |
| level 0 only, r = 4 | 41.8 | 61.7 | 101.5 | 181.2 |
| level 0 only, r = 5 | 40.7 | 59.6 | 97.3 | 172.8 |

Total GPU MB with a cache of 2,512 tiles (87.54 MB; page table and feedback picture not counted):

| case | 8 materials | 16 materials | 32 materials | 64 materials |
|---|---|---|---|---|
| full file | 109.1 | 130.6 | 173.7 | 259.9 |
| level 0 only, r = 1 | 195.5 | 303.5 | 519.5 | 951.5 |
| level 0 only, r = 2 | 128.4 | 169.3 | 251.1 | 414.6 |
| level 0 only, r = 3 | 111.6 | 135.7 | 184.0 | 280.4 |
| level 0 only, r = 4 | 107.4 | 127.4 | 167.2 | 246.8 |
| level 0 only, r = 5 | 106.4 | 125.3 | 163.0 | 238.4 |

One-time cost at load, per material: a decode of the whole level 0 takes 11.3 ms on the M5 Pro, 51.9 ms on the iPhone 17 Pro Max (from level 1 a quarter: 2.8 ms, 13.0 ms). The filter is not measured. For 64 materials, from level 0: 0.72 s on the M5 Pro, 3.32 s on the iPhone 17 Pro Max.

## 5. The three camera moves (v3c)

The 1920x1080 ground plane of `scripts/cache_sim.py`, 60 frames per second, one second, every tile of the plane its own tile. This is geometry and arithmetic. It is not a measurement in an engine. The sums over the levels equal the recorded simulation r1626.

New tiles per level in the 60 moving frames, sum (first frame: tiles needed from an empty cache):

| move | count | L0 | L1 | L2 | L3 | L4 | L5 and up |
|---|---|---|---|---|---|---|---|
| walk | first frame | 192 | 130 | 64 | 36 | 22 | 58 |
| walk | no eviction | 184 | 68 | 24 | 8 | 6 | 4 |
| walk | LRU 1.25 | 184 | 68 | 24 | 8 | 6 | 4 |
| run | first frame | 192 | 130 | 64 | 36 | 22 | 58 |
| run | no eviction | 790 | 282 | 98 | 34 | 16 | 8 |
| run | LRU 1.25 | 790 | 282 | 98 | 34 | 16 | 8 |
| turn | first frame | 192 | 130 | 64 | 36 | 22 | 58 |
| turn | no eviction | 311 | 170 | 85 | 46 | 27 | 140 |
| turn | LRU 1.25 | 329 | 179 | 92 | 49 | 28 | 147 |

Decode time per frame with the fixed cache (LRU, 1.25 times the first frame): mean, slowest frame, first frame from an empty cache, in ms. Levels 5 and up are in the cache before the move in every row. "Made from level 0 or 1" makes each tile by itself (nothing shared between tiles). The same with no eviction is in `results/p43_cost.json`.

| move | case | M5 mean | M5 most | M5 first | iPhone mean | iPhone most | iPhone first |
|---|---|---|---|---|---|---|---|
| walk | own levels | 0.06 | 0.16 | 5.2 | 0.26 | 0.75 | 23.9 |
| walk | level 0 only, made from level 0 (r = 5) | 0.52 | 6.07 | 108.7 | 2.41 | 27.90 | 500.0 |
| walk | level 0 only, made from level 1 (r = 5) | 0.17 | 1.57 | 30.0 | 0.77 | 7.22 | 138.0 |
| walk | level 0 only, r = 4, the rest from level 1 | 0.09 | 0.47 | 13.5 | 0.43 | 2.15 | 62.2 |
| walk | level 0 only, r = 3, the rest from level 1 | 0.07 | 0.26 | 6.8 | 0.31 | 1.19 | 31.1 |
| walk | level 0 only, r = 2, nothing made | 0.05 | 0.16 | 3.8 | 0.23 | 0.75 | 17.3 |
| run | own levels | 0.24 | 0.37 | 5.2 | 1.10 | 1.72 | 23.9 |
| run | level 0 only, made from level 0 (r = 5) | 1.74 | 8.17 | 108.7 | 8.00 | 37.60 | 500.0 |
| run | level 0 only, made from level 1 (r = 5) | 0.59 | 2.27 | 30.0 | 2.72 | 10.45 | 138.0 |
| run | level 0 only, r = 4, the rest from level 1 | 0.39 | 0.77 | 13.5 | 1.80 | 3.56 | 62.2 |
| run | level 0 only, r = 3, the rest from level 1 | 0.29 | 0.54 | 6.8 | 1.31 | 2.48 | 31.1 |
| run | level 0 only, r = 2, nothing made | 0.21 | 0.30 | 3.8 | 0.96 | 1.40 | 17.3 |
| turn | own levels | 0.13 | 0.29 | 5.2 | 0.61 | 1.35 | 23.9 |
| turn | level 0 only, made from level 0 (r = 5) | 2.40 | 8.17 | 108.7 | 11.03 | 37.60 | 500.0 |
| turn | level 0 only, made from level 1 (r = 5) | 0.67 | 2.15 | 30.0 | 3.10 | 9.91 | 138.0 |
| turn | level 0 only, r = 4, the rest from level 1 | 0.32 | 0.67 | 13.5 | 1.49 | 3.07 | 62.2 |
| turn | level 0 only, r = 3, the rest from level 1 | 0.17 | 0.29 | 6.8 | 0.79 | 1.35 | 31.1 |
| turn | level 0 only, r = 2, nothing made | 0.10 | 0.23 | 3.8 | 0.46 | 1.08 | 17.3 |

## What this does not say

- Nothing about quality. Whether made levels are as good as the file's own is the other part of P43.
- No time was measured here. The filter, the memory traffic of the source texels, and a decode in compute with tiles can all change the times.
- A device could keep decoded source texels and share them between tiles, or spread the work over frames and show a coarser level meanwhile. Neither is modelled.
- One view (a ground plane) and three moves. A wall that faces the camera wants other tiles (docs/unity-demo.md).
- The resident levels are plain 8-bit texels. A compressed form (ASTC) would be smaller and is not counted here.
- The memory totals are arithmetic on file bytes. A GPU layout can add bytes (docs/unity-demo.md: 16,656 bytes for the weights as 32-bit floats, for the files of that demo).
