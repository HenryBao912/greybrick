# The Unity demo, in summary

This is the long form of the README section "The Unity demo". The full write-up with every check and timing is [`unity-demo.md`](unity-demo.md). Paths in code font are from the repo root.

`unity/` is a Unity 6 project (6000.3.14f1, built-in pipeline). It loads the headline file of the hutong wall, decodes all 12 mip levels with an HLSL compute shader in 59 to 83 ms, and shows seven modes, switched with keys 1 to 7: original, ASTC at the same size, ASTC at the same quality, codec A decoded at load, codec A decoded per pixel, codec A through the texel cache, and the same with the cache stored as ASTC.

![Unity demo, mode 6: codec A through the texel cache](../results/figures/unity/screen/mode_6.png)

The compute decoder was checked against the PyTorch decode on every value of every level: 828 of 44,739,240 values differ, each by 1 of 255. The per-pixel mode takes 169 to 360 ms per frame, which is the reason the texel cache exists.

Mode 6 is the texel cache in the engine: a feedback pass at 1/8 resolution, a compute shader that decodes the wanted tiles into a cache texture of fixed size, and hardware filtering of that texture. With a complete cache its picture differs from mode 4 by at most 1 of 255 on a wall that faces the camera (u0026), and by up to 10 of 255 on a slanted floor, where the mip-level formula of the cache and that of the hardware do not agree everywhere. In the built player at 1080p it takes 0.23 to 0.33 ms per frame, against 0.11 to 0.24 ms for ASTC; this is wall-clock time with the CPU work included, and the spread between the three runs is large (u0027 to u0029). With one material mode 6 needs more GPU memory than ASTC: 25.1 MB against 5.6 MB, because the cache has a fixed size.

A second scene puts 1, 2, 4 and 8 materials on screen with one shared cache, against ASTC at the same quality (u0033 to u0048). The ASTC side of this scene uses the three-texture layout; with the best layout per material it would be 0 to 9% smaller. The results go against the codec:

| | ASTC | Codec A, texel cache |
|---|---|---|
| GPU memory, 8 materials, cache of 628 tiles | 42.1 MB | 43.4 MB |
| The same, cache of 2,512 tiles | 42.1 MB | 109.6 MB |
| Frame time, still camera | 0.11 to 0.23 ms | 0.3 to 0.5 ms (0.65 ms in one row, where the cache is exactly full) |
| Frame time, walking past new materials | 0.11 to 0.23 ms | 0.9 to 1.5 ms |

- **No memory saving up to eight materials.** The two are equal at eight with the smallest cache, and that cache does not hold the picture: with walls that face the camera, 92% of the pixels are on a coarser level.
- **The cache that holds every view tried has 2,512 tiles, about 90 MB.** By arithmetic it breaks even with ASTC at 35 materials and is 1.3x smaller at 64. With the smallest cache the arithmetic gives 9 materials and 1.7x.
- **New materials pop in.** At walking speed the worst frame is 30 to 32 dB, even with a large cache.
- **No anisotropic filtering.** A game that uses it gets a softer floor from the cache than from ASTC.

**A compressed cache helps, but not enough.** Mode 7 stores the cache tiles as ASTC 4x4, encoded on the GPU by a compute shader (u0051 to u0066). That is 3 bytes per texel where the plain cache has 8. The second compression costs 0.7 to 2.9 dB on level 0 (median 1.4), so the fair baseline is ASTC at that lower quality, 33.7 MB for the eight materials. With eight materials the cache mode then needs 30.7 MB with 628 tiles and 56.8 MB with 2,512 tiles. By arithmetic the break-even moves from 9, 18 and 35 materials to 7, 12 and 22 for the three cache sizes, and the saving at 64 materials with the large cache is 1.36x. The GPU encoder is about 1 dB below astcenc `-fast` on the normal and on AO and roughness, and 4.8 dB below it on colour (means of eight materials, same tiles); an encoder as good as `-fast` would give 18 materials by arithmetic. Tested on Metal on a Mac only.

The memory sizes are computed from the formats; Metal's own counter agrees to about 14 MB. One MB is 10^6 bytes in this document. The reason for all of this is that a decoded tile in the cache is uncompressed, 8 bytes per texel, about eight times ASTC at the same quality. The cache pays only when a small part of the loaded texels is in view. Write-up with every check and timing: [`docs/unity-demo.md`](unity-demo.md).

**On an iPhone.** The same scene, built for iOS, on an iPhone 17 Pro Max at the screen's own size (2868x1320, 120 Hz), one round (ui0001 to ui0003). It holds 120 Hz in every row, with ASTC textures and with the texel cache: no late frame in 30 rows of 600 frames. Drawn back to back, ASTC takes 0.35 to 0.90 ms of GPU time per frame. The texel cache takes 1.2 to 4.4 ms with a still camera (3.1 to 7.8 times ASTC) and 1.9 to 9.8 ms when the camera moves along the walls (3.4 to 10.9 times). With 4 or 8 materials and a moving camera the large cache still drops about 9 tiles per frame, so parts of the picture show a coarser level for a moment. Table: [`results/figures/unity_phone_table.md`](../results/figures/unity_phone_table.md).

[Back to the README](../README.md)
