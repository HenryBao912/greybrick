# What the codec costs at run time

This is the long form of the README section "What it costs". Paths in code font are from the repo root.

The 2.2x above is the size of the compressed data. It becomes a saving of GPU memory at run time only if the renderer never holds the decoded textures, and in the engine test further down it does not become one with up to eight materials.

ASTC is decoded and filtered by the GPU hardware. Codec A runs a network for every texel it reads. Measured on an Apple M5 Pro laptop GPU:

| | codec A, 64,64 decoder | 32,32 | 16,16 | ASTC |
|---|---|---|---|---|
| One decode per pixel, 2048x2048 | 10.4 ms | 4.2 ms | 1.4 ms | 0.074 ms |
| Trilinear filtering, 1080p (8 decodes per pixel) | 54.5 ms | 18.6 ms | 7.4 ms | about 0.2 ms |

One decode per pixel is 140, 56 and 19 times the cost of ASTC for the three decoders. The ASTC value needs care: the pass is so light that the GPU does not go to full clock for it. It reads 0.074 ms directly after a heavy pass and 0.35 ms after a pause (runs r1655 to r1734, five repeats). The first row of the table gives the full-clock value, because that is the state the decoders run in. The ASTC value in the second row is from an earlier run (r1175), before this control, and was not measured again. `docs/astc-vs-ours.md` quotes 0.12 to 0.15 ms and "10 to 87 times" from earlier runs, where ASTC was between the two states; that ratio is too low.

Compression is slow too. The headline runs take 272 to 335 s per material on the laptop, against 14 to 41 s for an ASTC chain at `-exhaustive`. Without mips it is 213 s, against about 5 s for ASTC `-thorough`.

So a renderer cannot sample this codec per pixel the way it samples ASTC. Three ways around that are in the repo.

**The texel cache (the one that needs no TAA).** Decode each texel once when it comes into view, into an ordinary texture, and let the hardware filter that. The Metal prototype (`shader/cache_demo.swift`) has a feedback pass, a budget of 32 tiles per frame, a fixed cache with eviction and a fallback level. At 1080p it takes 0.21 to 0.22 ms per frame with a still camera and 0.36 to 0.56 ms with a moving one, plus 0.13 to 0.19 ms of CPU, on a view where ASTC samples in 0.15 ms. The image is full trilinear filtering of the decoded chain to within 2 of 255; at most 0.6% of pixels are briefly on a coarser level. The price is a cache limited to 628 tiles, about 22 MB at 1080p, whatever the number of materials. That size was enough for the ground-plane views of the prototype. It is not a general bound: in the Unity demo, a wall that faces the camera between two mip levels wants up to 1,344 tiles, and the cache holds 628. The coarser level then stands in, and the picture stays at 39 dB or better against the full decode (u0026). Runtime memory is then the compressed files plus the cache. The first estimate, arithmetic on measured sizes, was 1.9x less than ASTC with 64 materials loaded and no gain under about 8. The Unity test with one to eight materials (below) is less kind: no saving up to eight, and the cache that holds the picture in every view tried there is four times larger than the prototype's. There is also no gain against an engine that already streams only the visible ASTC tiles. Measured again in both GPU clock states, the cache costs 1.5 times ASTC's sampling with a still camera. With a moving camera it costs 2.2 to 3.5 times with the 64,64 decoder and 1.7 to 2.5 times with the 32,32 one (r1655 to r1734, both sides at full clock). Table: [`results/figures/texel_cache_table.md`](../results/figures/texel_cache_table.md).

**On a phone.** The same texel cache loop on an iPhone 17 Pro Max (A19 Pro), 1920x1080, hutong wall, two runs (r1735 to r1766):

| GPU time per frame | 64,64 decoder | 32,32 decoder | ASTC on the same view |
|---|---|---|---|
| Still camera | 0.91 to 0.93 ms | 0.88 to 0.93 ms | 0.52 to 0.55 ms |
| Moving camera: walk, run, turn | 1.25, 2.1, 1.5 ms | 1.0, 1.3, 1.1 ms | 0.52 to 0.55 ms |

That is 1.7 times ASTC's sampling cost with a still camera. With a moving camera it is 2.3 to 4.0 times with the 64,64 decoder and 1.9 to 2.6 times with the 32,32 one. The CPU adds 0.9 to 1.2 ms per frame for the tile bookkeeping, which is as much as the GPU time and is not in these ratios. The image equals the Python view to the same level as on the laptop (largest difference 2 of 255). Decoding per pixel is out of reach on the phone: one decode per pixel at 2048x2048 takes 41, 18 and 6 ms for the three decoders, about 110, 50 and 16 times ASTC. Both sides of every ratio here were timed directly after a heavy pass, so that the GPU is at the clock of a busy frame; timed alone, ASTC on the phone reads 1.1 to 1.3 ms. The phone's ASTC value is less steady than the laptop's (0.28 to 0.57 ms at 2048x2048), so read the ratios as approximate. The thermal state was "nominal" in the first run and reached "fair" in the second, with the same times. App and method: [`phone/README.md`](../phone/README.md).

**Stochastic filtering.** One decode per pixel with a random texel choice. After 8 averaged frames with a still camera it is above ASTC (`-thorough`, equal memory) on all eight materials. One frame alone is 3 to 9 dB below ASTC, so it needs temporal anti-aliasing. Table: `results/figures/stochastic_table.md`.

**Decode once at load.** This is mode 4 of the Unity demo. It saves download and file size. It saves no runtime memory, because the GPU then holds a full uncompressed texture.

[Back to the README](../README.md)
