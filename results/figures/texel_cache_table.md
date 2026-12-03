# The texel cache mode: decode each needed texel once into an ordinary texture, let the hardware filter it

No decoder runs per pixel. Quality is our decoded chain under hardware trilinear filtering: the filtered-view column of `results/figures/headline_table.md`.
Timings: Metal on the laptop GPU (Apple M5 Pro), 1920x1080, hutong wall (downsampled from an 8K source), idle machine. A phone is slower.

## 1. The sampling pass (every frame)

| scene | texel cache: 2 page-table reads and 4 bilinear samples per pixel (run) | ASTC: 3 hardware trilinear samples (run) | within 1 step of the Python trilinear view |
|---|---|---|---|
| plane | 0.20 ms (r1574) | 0.15 ms (r1576) | 100.00% of values |
| wall | 0.25 ms (r1577) | 0.27 ms (r1579) | 100.00% of values |

## 1b. The working prototype: fill pass and sampling pass every frame, from an empty cache, one second of each camera move

`shader/cache_demo.swift`, 61 frames at 60 frames per second, the view repeating one 2048 material. GPU time of the whole frame, median of the repeats.
Which tiles a frame needs is computed on the CPU from the camera; a real engine would use a feedback pass (not in this section; section 1c has one).

| move | decoder | first frame, empty cache (tiles) | frames while moving: mean, slowest | sampling alone | new tiles per frame: mean, most | cache used after one second | last frame within 1 step of the Python view (run) |
|---|---|---|---|---|---|---|---|
| walk | 64,64 | 6.6 ms (369) | 0.34 ms, 0.52 ms | 0.18 ms | 4.2, 14 | 20.6 MB | 100.000% (r1582) |
| walk | 32,32 | 3.2 ms (369) | 0.25 ms, 0.33 ms | 0.18 ms | 4.2, 14 | 20.6 MB | 99.999% (r1583) |
| walk | 16,16 | 2.7 ms (369) | 0.22 ms, 0.28 ms | 0.18 ms | 4.2, 14 | 20.6 MB | 99.997% (r1581) |
| run | 64,64 | 7.1 ms (369) | 0.52 ms, 0.69 ms | 0.18 ms | 14.5, 26 | 41.1 MB | 100.000% (r1586) |
| run | 32,32 | 3.2 ms (369) | 0.34 ms, 0.42 ms | 0.18 ms | 14.5, 26 | 41.1 MB | 99.999% (r1587) |
| run | 16,16 | 2.1 ms (369) | 0.29 ms, 0.34 ms | 0.19 ms | 14.5, 26 | 41.1 MB | 99.997% (r1585) |
| turn | 64,64 | 8.9 ms (369) | 0.44 ms, 0.52 ms | 0.20 ms | 7.3, 16 | 26.9 MB | 100.000% (r1590) |
| turn | 32,32 | 4.3 ms (369) | 0.33 ms, 1.53 ms | 0.19 ms | 7.3, 16 | 26.9 MB | 99.999% (r1591) |
| turn | 16,16 | 2.1 ms (369) | 0.25 ms, 0.32 ms | 0.19 ms | 7.3, 16 | 26.9 MB | 99.997% (r1589) |

## 1c. The self-contained loop (P15.4): feedback pass, one frame of delay, a decode budget, a fixed cache with eviction, fallback to a coarser level

The same program, mode `loop`. A 240x135 feedback pass says which tiles are wanted; they are decoded one frame later, at most the budget per frame, coarser levels first;
the cache holds 628 tiles (21 MB) plus the always-present small levels; a pixel whose tile is missing shows the next coarser level. 61 frames of the move from an empty cache, then 30 frames holding still.
"Not final" = pixels that differ by more than 1 step of 255 from the image with every tile present. "While moving" = the second half of the move, after the cold start.

| move | decoder | budget, tiles per frame | cold start: complete at frame | while moving: GPU time mean, slowest | slowest frame of the whole run | CPU time per frame (feedback and tile choice) | tiles decoded per frame | pixels not final, worst frame | tiles evicted | holding still: GPU time, pixels not final (run) |
|---|---|---|---|---|---|---|---|---|---|---|
| walk | 64,64 | 32 | 12 | 0.36 ms, 0.49 ms | 0.85 ms | 0.14 ms | 4.2 | 0.00% | 0 | 0.21 ms, 0.000% (r1629) |
| walk | 32,32 | 32 | 12 | 0.27 ms, 0.34 ms | 0.52 ms | 0.13 ms | 4.2 | 0.00% | 0 | 0.22 ms, 0.002% (r1630) |
| walk | 16,16 | 32 | 12 | 0.26 ms, 0.31 ms | 0.42 ms | 0.13 ms | 4.2 | 0.02% | 0 | 0.21 ms, 0.020% (r1632) |
| run | 64,64 | 32 | 21 | 0.56 ms, 0.79 ms | 0.85 ms | 0.19 ms | 18.1 | 0.09% | 761 | 0.22 ms, 0.000% (r1633) |
| run | 32,32 | 32 | 21 | 0.37 ms, 0.45 ms | 0.52 ms | 0.17 ms | 18.1 | 0.10% | 761 | 0.21 ms, 0.002% (r1634) |
| run | 16,16 | 32 | 21 | 0.33 ms, 0.38 ms | 0.42 ms | 0.17 ms | 18.1 | 0.11% | 761 | 0.22 ms, 0.021% (r1636) |
| turn | 64,64 | 32 | 16 | 0.43 ms, 0.50 ms | 0.85 ms | 0.15 ms | 7.2 | 0.57% | 178 | 0.22 ms, 0.000% (r1637) |
| turn | 32,32 | 32 | 16 | 0.31 ms, 0.36 ms | 0.52 ms | 0.15 ms | 7.2 | 0.58% | 178 | 0.22 ms, 0.003% (r1638) |
| turn | 16,16 | 32 | 17 | 0.28 ms, 0.31 ms | 0.42 ms | 0.14 ms | 7.2 | 0.60% | 178 | 0.21 ms, 0.017% (r1640) |
| run | 64,64 | 16 | 70 | 0.49 ms, 0.51 ms | 0.55 ms | 0.20 ms | 16.0 | 32.07% | 512 | 0.21 ms, 0.000% (r1641) |
| run | 64,64 | 64 | 8 | 0.56 ms, 0.78 ms | 1.46 ms | 0.20 ms | 18.1 | 0.09% | 807 | 0.21 ms, 0.000% (r1643) |

## 1d. Eight materials in one view, one cache (P15.5)

Each 2048x2048 repeat of the plane shows one of the eight materials (the tool's default two-decoder files). All eight sets of latents are in GPU memory (18.3 MB of files) and share the one cache of 628 tiles (21 MB).
The loop of section 1c, budget 32 tiles per frame. The last frame is also checked against Python, each pixel from its own material's decoded chain.

| move | decoder | cold start: complete at frame | while moving: GPU time mean, slowest | one material (section 1c) | CPU time per frame | tiles decoded per frame | pixels not final, worst frame | tiles evicted | holding still: GPU time, pixels not final | last frame within 1 step of Python (run) |
|---|---|---|---|---|---|---|---|---|---|---|
| walk | 64,64 | 14 | 0.38 ms, 0.52 ms | 0.36 ms, 0.49 ms | 0.13 ms | 4.9 | 0.00% | 67 | 0.22 ms, 0.000% | 100.000% of values (r1646) |
| walk | 32,32 | 14 | 0.28 ms, 0.35 ms | 0.27 ms, 0.34 ms | 0.12 ms | 4.9 | 0.00% | 67 | 0.22 ms, 0.002% | 100.000% of values (r1647) |
| run | 64,64 | 26 | 0.62 ms, 0.83 ms | 0.56 ms, 0.79 ms | 0.19 ms | 20.4 | 0.04% | 936 | 0.21 ms, 0.000% | 100.000% of values (r1648) |
| run | 32,32 | 26 | 0.39 ms, 0.51 ms | 0.37 ms, 0.45 ms | 0.16 ms | 20.4 | 0.04% | 936 | 0.22 ms, 0.000% | 100.000% of values (r1649) |
| turn | 64,64 | 25 | 0.49 ms, 0.55 ms | 0.43 ms, 0.50 ms | 0.17 ms | 10.7 | 0.59% | 414 | 0.24 ms, 0.000% | 100.000% of values (r1650) |
| turn | 32,32 | 25 | 0.33 ms, 0.38 ms | 0.31 ms, 0.36 ms | 0.14 ms | 10.7 | 0.59% | 414 | 0.23 ms, 0.001% | 100.000% of values (r1651) |

## 2. Filling the cache (only when new texels come into view)

Decode time per texel, one decode per pixel in the shader, 16-bit floats (runs r1431, r1432, r1428): 64,64 3.21 ns, 32,32 1.10 ns, 16,16 0.46 ns.
One tile of 64x64 texels: 64,64 13.2 microseconds, 32,32 4.5 microseconds, 16,16 1.9 microseconds.

The plane view at 1920x1080, 60 frames per second, one second of each camera move (simulation r1626; geometry only):

| move | tiles needed in a frame (texels per pixel) | new tiles per frame: mean, most | decode per frame, 64,64: mean, most | the same with 16,16 | first frame from an empty cache: 64,64; 16,16 | cache after one second, nothing evicted |
|---|---|---|---|---|---|---|
| walk | 502 (1.10) | 4.9, 14 | 0.06 ms, 0.18 ms | 0.009 ms, 0.026 ms | 6.6 ms; 0.9 ms | 796 tiles, 26.5 MB |
| run | 502 (1.10) | 20.5, 36 | 0.27 ms, 0.47 ms | 0.038 ms, 0.068 ms | 6.6 ms; 0.9 ms | 1730 tiles, 57.5 MB |
| turn | 502 (1.10) | 13.0, 30 | 0.17 ms, 0.39 ms | 0.024 ms, 0.056 ms | 6.6 ms; 0.9 ms | 1281 tiles, 42.6 MB |

Counted with nothing repeating in view (the general case). A cached tile is 66x66 texels x 8 bytes = 34848 bytes.

## 3. Memory, as arithmetic on the measured sizes (not measured in an engine)

One 2048 material, mean of the eight: our chain file 2.28 MB; the ASTC chain of equal level-0 quality (-exhaustive) 5.02 MB.
The cache at 1080p: 16.7 MB for the tiles of one frame. A fixed cache of 1.25 times that, 20.8 MB, with least-recently-used eviction needs at most 6% more decodes than a cache that never evicts (simulation, three moves). Never evicting for one second of the fastest move: 57.5 MB.

| materials loaded | ASTC, all in memory | ours: files + the fixed 21 MB cache | ratio | ours: files + the 57 MB cache | ratio |
|---|---|---|---|---|---|
| 8 | 40 MB | 39 MB | 1.03x | 76 MB | 0.53x |
| 16 | 80 MB | 57 MB | 1.40x | 94 MB | 0.85x |
| 32 | 161 MB | 94 MB | 1.71x | 131 MB | 1.23x |
| 64 | 321 MB | 167 MB | 1.92x | 204 MB | 1.58x |
| 128 | 642 MB | 313 MB | 2.05x | 350 MB | 1.84x |
| 256 | 1285 MB | 605 MB | 2.12x | 642 MB | 2.00x |

The other way round: ASTC gets all of our runtime memory, the cache included, spread over the same materials (its best -exhaustive mix within that chain memory, by the headline's rule). Level 0, ours over ASTC, eight materials:

| materials loaded | chain bpp ASTC may use (ours: 4.57) | ours over ASTC on level 0: range, median | materials where ours is above |
|---|---|---|---|
| 8 | 9.77 | -2.80 to +1.87 dB, +0.33 | 5 of 8 |
| 16 | 7.17 | -1.32 to +3.29 dB, +2.04 | 6 of 8 |
| 32 | 5.87 | -0.01 to +5.06 dB, +3.71 | 7 of 8 |
| 64 | 5.22 | +0.29 to +5.14 dB, +3.96 | 8 of 8 |
| 128 | 4.89 | +1.22 to +7.12 dB, +4.75 | 8 of 8 |
| 256 | 4.73 | +1.22 to +7.12 dB, +4.75 | 8 of 8 |
| no cache (the headline's comparison, seed 0) | 4.57 | +1.22 to +7.12 dB, +4.75 | 8 of 8 |

Break-even: the cache pays for itself above 8 materials (the fixed cache) or 21 materials (the larger cache).
With many materials the ratio approaches 2.20x, the ratio of the files alone.

Against an engine that already streams only the ASTC tiles in view: those tiles are about 1.8 MB for the same frame (1.10 texels per pixel at 7.5 bits per texel), against 16.7 MB for our cached tiles. There the cache costs more runtime memory than ASTC; what remains is the smaller download.

The arithmetic of sections 2 and 3 is logged as r1654.
