# Unity demo: codec A in a real engine

Built Sun 15 Nov 2026; mode 6 (the texel cache) added 2 Dec 2026; the latents packed tightly on the GPU and the second scene (many materials, one cache) added later on 2 Dec; mode 7 (the cache with its tiles stored as ASTC) added that night. Unity 6000.3.14f1, Metal, Apple M5 Pro. Every measured number below names its run in `results/unity_runs.jsonl` (ids `u....`) or `results/runs.jsonl` (ids `r....`). Sizes that are computed say how. 1 MB = 10^6 bytes.

## What this is, and what it is not

- **It is** proof that codec A runs in a real engine: Unity loads the headline file (r1049), an HLSL compute shader (计算着色器) decodes it, and the result matches the PyTorch decode within GPU rounding.
- **It is not** a new research result. The quality and file-size numbers stay the Python ones. For one material the per-frame numbers to quote stay the Metal ones. The sections on many materials and on the compressed cache give the engine's own memory and frame-time results.
- **The honest limit of mode 4:** decode at load (加载时解码) leaves a full uncompressed texture on the GPU. It saves download and file size, not runtime memory. The scene says this on screen.
- **Mode 6 is the texel cache (纹素缓存) in the engine**, ported from the Metal prototype (`shader/cache_demo.swift`): the GPU holds the latents, the weights and one cache texture of fixed size; each texel is decoded once when it comes into view; the hardware filters the cache. Its section is at the end: "Mode 6: the texel cache".
- **The honest limit of mode 6:** this demo has one material. With one material the cache needs more GPU memory than ASTC (25.13 MB against 5.61 MB). The cache does not grow with the number of materials, so the saving can only start when many are loaded. The second scene measures that: see "Many materials, one cache". It also found a view that wants more tiles than the cache holds (see "The cache is too small for a wall between two mip levels").

## How to run it

- **Editor:** Unity Hub > Add project from disk > `unity/`. Open `Assets/Scenes/Demo.unity`, press Play.
- **Built app:** `unity/Build/NeuralTextureDemo.app` (not in git; rebuild with the menu Demo > Build Player).
- **Keys:** 1 to 7 mode, V view (lit, colour, normal, roughness, AO), F vsync on or off, arrows or WASD move, Q and E zoom.
- **First:** `.venv/bin/python scripts/unity_export.py` must have run once on this machine. It copies the files the scene loads and writes the references for the checks.

Screenshots of every mode with the labels: `results/figures/unity/screen/mode_1.png` to `mode_7.png` (taken again on 2 Dec with the seven-mode labels).

## The seven modes

| Key | Mode | File, full mip chain | Level-0 PSNR | GPU memory this mode needs |
|---|---|---|---|---|
| 1 | Original (uncompressed) | 85.33 bpp, 44.74 MB | reference | 67.11 MB (3 x RGBA8) |
| 2 | ASTC, same size (10x10, 10x10, 12x12) | 4.63 bpp, 2.43 MB | 28.78 dB | 2.43 MB |
| 3 | ASTC, same quality (8x8, 5x5, 12x12) | 10.71 bpp, 5.61 MB | 33.96 dB | 5.61 MB |
| 4 | Codec A, decoded once at load | 4.57 bpp, 2.39 MB | 33.94 dB | 67.11 MB (3 x RGBA8) |
| 5 | Codec A, decoded per pixel every frame | 4.57 bpp, 2.39 MB | as mode 4 | 2.41 MB (latents + weights) |
| 6 | Codec A, texel cache | 4.57 bpp, 2.39 MB | as mode 4 | 25.13 MB (latents + weights + cache) |
| 7 | Codec A, texel cache, ASTC | 4.57 bpp, 2.39 MB | 32.57 dB (u0053) | 13.06 MB (latents + weights + ASTC cache) |

- Sizes: u0007 (export) and u0022. PSNR: measured in Unity by reading the textures back from the GPU, u0022.
- ASTC is astcenc `-exhaustive` (the P13 files), the same baseline the headline quotes. Block sizes are for colour, normal, packed.
- GPU sizes are computed from the texture formats, not read from a profiler.
- Mode 5's 2.41 MB is computed: (594,193 `uint`s of latents + 8,328 weights) x 4 bytes. A cell of grid 0 is 16 bits, so two of them share one `uint`; the 69,905 cells of the smaller grids are 32 bits each. That is the file's latents rounded up to whole `uint`s. The weights are 32-bit floats on the GPU (33 kB) and FP16 in the file (17 kB). Until 2 Dec every cell had its own `uint` and the mode needed 4.51 MB; the decode is the same value for value (u0034, u0035).
- Mode 6's 25.13 MB is computed (u0035): latents and weights 2.41 MB as mode 5, the cache texture 22.51 MB (2508 x 1122 texels, two RGBA8 textures: 635 slots of 66 x 66), the page table 0.009 MB, the feedback picture 0.19 MB at 1920x1080 (RGBA8 and a 16-bit depth buffer).
- Mode 7's 13.06 MB is computed (u0065): latents and weights 2.41 MB, the ASTC cache texture 8.82 MB (2,448 x 3,604 texels at 8 bits each: 635 slots of 204 x 68), the three small textures a frame's tiles pass through 1.63 MB, the page table and the feedback picture as mode 6. Its level-0 score is under mode 4's because the tiles are compressed a second time; the screen says "under mode 4". See "The compressed cache: tiles stored as ASTC".
- The column is what each mode needs by itself. The demo keeps all seven loaded so that switching is instant, about 183 MB in total.

## Checks

**1. The loader reads the file the way the trainer wrote it (u0021).** `CodecFile.cs` builds 1,118,481 grid cells and 8,328 weights. Their SHA-256 hashes equal the hashes Python computed from the trained model. Counted bytes: 2,393,428 = 4.565 bpp, the same as r1049.

**2. The compute decoder matches PyTorch within GPU rounding (u0022).** Every level, every value, against the PyTorch decode of the same file:

| Level | Values | Differ | Largest difference |
|---|---|---|---|
| 0 | 33,554,432 | 635 | 1 of 255 |
| 1 | 8,388,608 | 138 | 1 of 255 |
| 2 | 2,097,152 | 39 | 1 of 255 |
| 3 | 524,288 | 9 | 1 of 255 |
| 4 | 131,072 | 7 | 1 of 255 |
| 5 to 11 | 43,688 | 0 | 0 |

In total 828 of 44,739,240 values differ, each by one 8-bit step. PSNR against the original, level 0: 33.9441 dB in Unity, 33.9441 dB in PyTorch, 33.9441 dB in r1049.

**3. The readback path is exact (u0022).** The Original mode read back from the GPU is identical to the reference chain on all six scored levels.

**4. ASTC is loaded correctly (u0022).** Level 0 read back from the GPU: 28.7782 dB (same size) and 33.9565 dB (same quality). Python with astcenc's own decoder recorded 28.7803 and 33.9582 dB (`results/astc_exhaustive_mixes.json`). All six block sizes, 5x5 included, are supported on this GPU (u0020).

**5. Mode 5 shows the same picture as mode 4 (u0023).** Three 1920x1080 views, 8-bit RGB: the largest difference is 1 of 255, on 0.6% to 2.1% of the values.

All five checks were re-run after the last code change of 15 Nov. Checks 1, 2, 3, 4 and 5 were run again on 2 Dec after mode 6 went in (u0030, u0031, u0032): the same counts and scores, value for value. Checks 1 to 4 were run once more after the latents were packed tightly on the GPU (u0033, u0034): again the same, value for value. The checks of mode 6 are in its own section.

## Timing (u0018, u0019, u0024)

Built player, 1920x1080, vsync off, the wall fills the screen, labels off. Time per frame is wall-clock: the time until the GPU has finished N frames, divided by N. Five rounds over all modes per run; the table gives the median of each run. u0024 is the run on the final code.

| Mode | u0018 | u0019 | u0024 |
|---|---|---|---|
| Original | 0.205 | 0.204 | 0.255 |
| ASTC, same size | 0.129 | 0.149 | 0.249 |
| ASTC, same quality | 0.135 | 0.146 | 0.138 |
| Codec A, decoded at load | 0.207 | 0.193 | 0.191 |
| Codec A per pixel, level 0 (4 decodes per pixel) | 171.4 | 169.0 | 177.2 |
| Codec A per pixel, between two levels (8 decodes per pixel) | 345.7 | 345.4 | 360.5 |

All values are ms per frame.

- **Decoded codec A costs about the same per frame as the uncompressed original:** 0.19 to 0.21 ms against 0.20 to 0.26 ms. After the decode it is an ordinary texture.
- **ASTC is not clearly cheaper in this measurement.** It is lower in most rows, but the same-size ASTC row reads 0.13, 0.15 and 0.25 ms in the three runs, and single rounds of the four texture modes range from 0.11 to 0.67 ms. The spread is as large as the difference, so this demo gives no ratio. The machine was in normal use.
- **Decode at load (解码一次): 59 to 77 ms** for all 12 mip levels (fifteen repeats over the three runs). The decode inside the load was 81.4, 72.1 and 74.0 ms. Wall-clock: upload, 12 dispatches, wait for the GPU. Reading and unpacking the file on the CPU: 8.0, 10.8 and 11.2 ms.
- **The first logged run of the player decoded in 135.8 ms (u0009, one sample).** I believe that includes compiling the shader for the GPU, but the record does not show the cause.
- **Per pixel: 169 to 360 ms per frame.** This is why the texel cache exists. The decodes per pixel follow from the view (mip level 0, and 0.46 with the texture repeated 1.4 times); they are not measured.
- **These per-pixel times are not comparable with the Metal prototype's.** Metal measured 54.5 to 54.7 ms on its wall scene with 8 decodes per pixel (r1173, r1183) and 44.8 to 45.4 ms on the ground plane with 6.55 (r1168, r1178). Three things differ: the Metal shader uses half floats and 4-wide dot products while this one is written to be read (32-bit floats, plain loops); Metal reports GPU time while this is wall-clock; and the Metal runs used the two-decoder files, not the r1049 file.

## Mode 6: the texel cache

### What it is

The loop of the Metal prototype, in Unity's built-in pipeline:

1. **Feedback pass.** The wall is drawn once more at 1/8 resolution (240 x 135) with `CacheFeedback.shader`. Each pixel writes which tiles a trilinear lookup at that place wants: one tile on each of its two mip levels. A tile is 64 x 64 texels of one mip level.
2. **Readback.** The small picture is read back from the GPU without waiting (`AsyncGPUReadback`). In the timing runs one picture arrived per frame (0.98 to 1.01 pictures used per frame).
3. **Tile manager, on the CPU** (`TexelCache.cs`). Tiles that are wanted and not in the cache are queued, coarser levels first. At most 32 are decoded per frame. The cache has 628 slots for tiles that come and go and 7 for the levels of 64 texels and smaller, which are decoded at the start and stay. When every slot is taken, the tile that was seen longest ago gives up its slot, but never one that the latest feedback picture named.
4. **Decode.** One dispatch of `TexelCache.compute` per frame decodes the new tiles straight into the cache texture, each with a border of one texel. It uses the same `CodecDecode.hlsl` as modes 4 and 5.
5. **Picture.** `Wall.shader` (keyword `TEXEL_CACHE`) works out the mip level as the per-pixel mode does. On each of the two levels it reads the tile's place from the page table and takes one bilinear sample of the cache texture. The hardware filters; no decoder runs per pixel; nothing is accumulated over frames, so no TAA is needed. If a tile is not in the cache, the next coarser level that is there stands in.

### Checks (u0026)

Run in batch mode with `CacheCheck.Run`, 1920x1080 pictures, 8-bit RGB values. Run again as u0035 after the cache was changed to hold several materials and the latents were packed tightly: every count and score below came out the same.

**6. With every wanted tile in the cache, mode 6 shows the same picture as mode 4.** Four camera positions; on one of them also the colour, normal, roughness and AO views, so all 8 channels are compared. Mode 4 is codec A decoded at load with hardware trilinear filtering.

| View | Mip levels | Slots in use | Values that differ | Largest difference |
|---|---|---|---|---|
| wall (the whole wall) | between 1 and 2 | 327 | 38,241 of 6,220,800 | 1 of 255 |
| corner, lit | between 0 and 1 | 413 | 42,566 | 1 |
| corner: colour, normal, roughness, AO | between 0 and 1 | 413 | 37,134; 46,982; 31,887; 42,708 | 1 |
| full (the wall fills the screen) | 0 | 547 | 3,260 | 1 |
| close (single texels are large) | 0, magnified | 22 | 1,590 | 1 |

That is 0.03% to 0.76% of the values, each by one 8-bit step, and no pixel on a coarser level. From an empty cache these views were complete after 2 to 18 frames.

**7. A moving camera from an empty cache.** The feedback picture of a frame is used exactly one frame later, so the run is the same every time. Each frame is compared with mode 4 on the same view.

| Path | Frames until under 0.1% of the wall's pixels are on a coarser level | After that, while moving | Tiles decoded, dropped |
|---|---|---|---|
| pan: 0.6 m from the wall, over the whole wall, at most about 7 texels per frame, 600 frames | 8 | at most 0.93% of the pixels on a coarser level, in 77 of 591 frames; mean 0.04% in the second half; lowest PSNR against mode 4 39.2 dB | 993, 365 |
| zoom: from 2.6 m to 0.9 m in 120 frames | 10 | up to 87.3% of the pixels on a coarser level; mean 46% in the second half; lowest PSNR against mode 4 39.0 dB | 1,120, 492 |

After each path the camera holds still for 30 frames. The picture is then complete again (after 0 and 2 frames) and differs from mode 4 by at most 1 of 255.

The two rows are from u0040, the run after the picture pass learned to take a texel from the neighbouring tile's border (see "Many materials, one cache", what I found). Before that change (u0026, u0035) the pan row read 1.02%, 83 of 592 frames, 0.05% and 38.8 dB, and the zoom row 87.5%; the tiles decoded and dropped are the same.

### The cache is too small for a wall between two mip levels

The zoom path is the important result of this port. From frame 52 to the end of the move the view wants more tiles than the 628 the cache holds, up to 1,344 in one frame: every tile of levels 0, 1 and 2 of the material. The reason is plain arithmetic. A trilinear lookup between level L and level L+1 needs both. When the surface faces the camera, the finer level has up to 4 texels per screen pixel and the coarser one up to 1. The prototype's cache size came from its ground-plane view, where most of the screen sees the plane at a slant and one pixel needs far fewer texels (1.10 per pixel in `scripts/cache_sim.py`).

What the loop does then is the right thing, and the picture stays usable: coarser levels are decoded first, so level 1 is complete and stands in for the level-0 tiles that have no slot. At the worst frame for the count (87.3% of the pixels) the level-0 weight is 1%, and the picture is 64 dB from mode 4. The worst picture is 39.0 dB, near the end of the move, where level 0 carries 91% of the weight and 24% of the pixels still wait for it.

So the statement "one cache of about 21 MB, whatever the number of materials" needs a condition: it holds for views like the ground plane. A surface that faces the camera between two mip levels can want about twice as many tiles at 1080p as the cache has. Larger caches, and several materials in one cache, are measured in the section "Many materials, one cache".

### Timing (u0027, u0028, u0029)

Built player, 1920x1080, vsync off, the wall fills the screen, labels off. Wall-clock time per frame, as above: the time until the GPU has finished N frames, divided by N. Five rounds over all rows per run; the table gives the median of each run. Every row is timed the same way and frames follow each other with no pause, so the GPU is busy in every row; no row is a light pass timed after an idle moment. Still: the camera 0.9 m from the wall. Moving: the pan path of check 7, from its first frame in every row.

| Mode | u0027 | u0028 | u0029 |
|---|---|---|---|
| Original, still | 0.234 | 0.171 | 0.169 |
| ASTC, same size, still | 0.243 | 0.113 | 0.124 |
| ASTC, same quality, still | 0.154 | 0.130 | 0.123 |
| Codec A, decoded at load, still | 0.176 | 0.157 | 0.164 |
| **Codec A, texel cache, still** | 0.292 | 0.228 | 0.225 |
| Original, moving | 0.184 | 0.153 | 0.149 |
| ASTC, same size, moving | 0.146 | 0.107 | 0.131 |
| ASTC, same quality, moving | 0.167 | 0.122 | 0.127 |
| Codec A, decoded at load, moving | 0.132 | 0.133 | 0.138 |
| **Codec A, texel cache, moving** | 0.325 | 0.266 | 0.274 |
| Codec A per pixel, level 0 | 173.4 | 172.2 | 168.2 |
| Codec A per pixel, between two levels | 361.2 | 342.8 | 343.6 |

All values are ms per frame.

- **The texel cache costs about 0.1 ms per frame more than the texture modes here.** Still: 0.23 to 0.29 ms against 0.11 to 0.24 ms for ASTC. Moving: 0.27 to 0.33 ms against 0.11 to 0.17 ms. In the two quieter runs (u0028, u0029) that is 1.8 to 2.0 times ASTC with a still camera and 2.1 to 2.5 times with a moving one. The Metal prototype measured 1.5 times and 1.7 to 3.5 times as GPU time.
- **This is wall-clock time and it includes the CPU work**: the feedback draw, the readback, the tile manager. It is not split into GPU and CPU here. These three runs are from before the later changes of 2 Dec (latents packed tightly, a depth buffer in the feedback pass, the neighbour lookup in the picture pass, one search less in the tile manager); mode 6 was not timed again in this scene. The second scene times the same code with one material in its rows "1 material".
- **The moving row is light work for the cache**: 1.15 to 1.23 tiles decoded and dropped per frame. The prototype's walk decodes 4.2 per frame and its run 14.5.
- **The spread is large.** Single rounds of the cache rows range from 0.20 to 0.72 ms, of the texture rows from 0.10 to 0.50 ms. u0027 is higher than the other two in most rows. The machine was in normal use.
- **The per-pixel mode** takes 168 to 361 ms per frame for the same texels.
- Decode at load in these runs: 62 to 83 ms (fifteen repeats); the decode inside the load was 115.5, 80.8 and 83.0 ms.

### What I found on the way, mode 6

- **The cache size of the prototype does not cover every view.** See the section above. This is the main finding.
- **A missing tile can fall back a long way.** On the pan path the camera is close and only level 0 is wanted, so levels 1 to 4 are not in the cache. A tile that comes into view shows the 64 x 64 level until it is decoded one frame later. That is the 39.2 dB frame (0.9% of the pixels). The prototype has the same rule. Asking for one coarser level as well would soften it; not built.
- **No integer render target either.** The feedback picture packs each wanted tile into two bytes of an ordinary RGBA8 target (`level << 10 | tile y << 5 | tile x`), because integer textures were already refused for sampling on this GPU (u0020). RGBA8 stores the bytes exactly: linear target, no blending, no multisampling.
- **The page table is a buffer, like the latents.** One `uint` per tile, 2,208 entries, read in the pixel shader.
- **No staging texture.** The prototype decodes into a small staging texture and copies, because drawing into the large cache texture cost time in proportion to its size. A compute shader writes single texels of the cache texture directly, so the copy is not needed here.
- **The feedback pass asks for the level on the other side too.** Its derivatives are taken at 1/8 resolution and the picture's at full resolution, so close to a whole mip level the two can disagree. Every second feedback pixel then asks for the pair of levels on the other side. On this wall, which faces the camera, the two agree anyway.
- **The picture pass must work out the mip level itself**, with the same formula as the per-pixel mode. Check 6 shows it lands within one 8-bit step of the hardware's own trilinear filtering.

## Many materials, one cache

The second scene, `Assets/Scenes/Materials.unity` (`ManyDemo.cs`). Its question: with several materials that share ONE texel cache, when does codec A need less GPU memory than ASTC of the same quality, and what does the picture cost there? Until now that was arithmetic on file sizes (r1654). Here it is run in the engine. Added 2 Dec 2026.

### What it is

- **Eight materials**, the eight of the headline table in its order: hutong wall, tiles, ground, wood floor, fabric, rock, bark, stand-in bricks. Each is the seed-0 headline file (4.565 bpp, 2,393,428 bytes).
- **Eight places.** With N materials (1, 2, 4 or 8), place p shows material p mod N. The surfaces on screen are the same for every N; only the number of different materials changes.
- **Two modes.** ASTC: three ASTC textures per material, the cheapest `-exhaustive` mix whose level-0 PSNR reaches ours (the rule of mode 3). Texel cache: the latents and weights of every material and one cache texture for all of them. One page table, one feedback pass with a depth buffer, one budget of 32 tiles per frame, one least-recently-seen order over the tiles of all materials. The feedback picture has 3 bits for the material, so 8 is the limit of this build.
- **Three cache sizes:** 628 tiles (the prototype's, 22.5 MB for one material), 1,256 and 2,512.
- **Three arrangements**, 2 m x 2 m surfaces with the texture once across each:
  - floor: 2 across and 4 deep on the ground, the camera 1 m above it, looking 30 degrees down. The slanted view of the prototype.
  - walls: 4 across and 2 high, facing the camera from 3.46 m. They fill the picture and sit between mip levels 1 and 2. The hard case of the one-material port.
  - walk: 8 in a row, the camera 1.2 m away (between levels 0 and 1), walking along the row and back: 16 m in 600 frames, 1.6 m/s at 60 frames per second.
- **Both modes are filtered the same way: plain trilinear.** The project's quality level forces anisotropic filtering on for ordinary textures, and the cache has none. So the ASTC textures and the reference textures of this scene are set to never use it (`anisoLevel = 0`). What that hides is in "Against codec A" below.

Pictures (eight materials, the 2,512-tile cache, with the labels): `results/figures/unity/many/many_floor.png`, `many_walls.png`, `many_walk.png`. The walk picture is taken while moving; the wall that has just come into view on its right edge is still on a coarse level.

### The data (u0036)

`scripts/unity_export.py materials` writes `Assets/StreamingAssets/materials/` (59 MB, not in git).

| Material | Our level 0, dB (run) | ASTC mix: colour, normal, packed | ASTC level 0, dB | ASTC on the GPU | Codec A file |
|---|---|---|---|---|---|
| hutong_wall | 33.94 (r1049) | 8x8, 5x5, 12x12 | 33.96 | 5.61 MB | 2.39 MB |
| acg_tiles101 | 39.93 (r1051) | 5x5, 10x10, 12x12 | 40.19 | 5.12 MB | 2.39 MB |
| acg_ground054 | 31.63 (r1052) | 8x8, 5x5, 10x10 | 31.77 | 5.89 MB | 2.39 MB |
| acg_woodfloor051 | 44.99 (r1053) | 8x8, 12x12, 10x10 | 45.00 | 2.92 MB | 2.39 MB |
| acg_fabric061 | 33.99 (r1054) | 6x6, 5x5, 10x10 | 34.17 | 6.99 MB | 2.39 MB |
| acg_rock035 | 30.88 (r1055) | 12x12, 4x4, 12x12 | 33.12 | 6.85 MB | 2.39 MB |
| acg_bark012 | 30.33 (r1056) | 8x8, 6x6, 8x8 | 30.39 | 5.29 MB | 2.39 MB |
| standin_bricks | 33.34 (r1050) | 8x8, 8x8, 12x12 | 33.51 | 3.42 MB | 2.39 MB |

ASTC is 42.09 MB for the eight, 5.26 MB a material on average. Codec A is 2.41 MB a material on the GPU (see the next part). The ASTC scores are the recorded ones of `results/astc_exhaustive_mixes.json`; 18 small levels of two materials were not on disk and were encoded again with astcenc `-exhaustive`, and every chain has exactly the recorded size.

### Tight packing of the latents (u0033, u0034, u0035)

Before this step every grid cell had its own 32-bit `uint` on the GPU and a material took 4.51 MB there, against a 2.39 MB file. A cell of grid 0 is 8 latents x 2 bits = 16 bits, so two of them now share one `uint` (`CodecFile.cs`, `ReadCell` in `CodecDecode.hlsl`); the cells of the smaller grids are 32 bits and keep theirs. A material is now 2,410,084 bytes on the GPU: 594,193 `uint`s of latents and 8,328 weights as 32-bit floats. That is the file plus 16,656 bytes, because the weights are FP16 in the file.

The decode did not change: the loader hashes (u0033), the compute decode against PyTorch on all 12 levels (u0034: 635, 138, 39, 9 and 7 values differ on levels 0 to 4, each by 1 of 255, none on levels 5 to 11) and every count of the mode 6 check (u0035) are the same as before, value for value. Measured by Metal, the buffers of 1, 2, 4 and 8 materials take 2.44, 4.88, 9.76 and 19.53 MB (u0047; the sizes say 2.41, 4.82, 9.64 and 19.28 MB).

### GPU memory (u0047, u0048)

Computed from the formats, and measured: `MTLDevice.currentAllocatedSize`, which is what Metal says the whole process has allocated, read with nothing loaded and again with the mode loaded and drawn (`GpuMemory.cs` calls it through the Objective-C runtime; no plugin). One process per cell, two sweeps. MB = 10^6 bytes. 1920x1080.

| Materials | ASTC: computed; measured | Cache, 628 tiles | Cache, 1,256 tiles | Cache, 2,512 tiles |
|---|---|---|---|---|
| 1 | 5.61; -2.1, 6.3 | 25.13; 28.2, 31.1 | 47.64; 48.2, 44.0 | 91.34; 96.6, 105.0 |
| 2 | 10.73; 12.5, 8.3 | 27.54; 29.4, 33.6 | 50.06; 53.5, 54.9 | 93.76; 96.3, 92.1 |
| 4 | 19.54; 22.7, 22.7 | 33.71; 32.8, 41.2 | 54.89; 55.6, 64.0 | 98.59; 101.2, 105.4 |
| 8 | 42.09; 47.7, 47.7 | 43.38; 55.2, 46.8 | 65.89; 79.3, 79.3 | 109.59; 116.5, 116.5 |

- **Computed** = ASTC blocks; or latents and weights + the cache texture (two RGBA8 textures; 22.51, 45.02 and 88.72 MB for one material, a little more with more materials because each adds 7 always-present tiles) + the page table (8,832 bytes a material) + the feedback picture (0.19 MB: RGBA8 and 16-bit depth at 240 x 135).
- **The measured numbers are coarse.** The number of the process moves by itself in steps of 4.19 MB (4 MiB) while frames are drawn: with nothing loaded it read between 198.1 and 256.7 MB. Each state is therefore read 60 times, 5 frames apart, and the smallest value counts. Even so the two sweeps differ by up to 8.4 MB in a cell, and one cell is negative. Read them as "the computed size is right to within about 8 MB", not as a second set of numbers. They sit above the computed sizes more often than below: by 5.6 MB for ASTC with eight materials, by 3 to 13 MB for the cache rows with eight.
- **Two earlier ways to measure failed** and are kept in the log as that: u0038 loaded one configuration after another in one process, but freed GPU memory does not come back at once; u0042 and u0043 used one process per configuration but read each state once.

### The break-even

- **With eight materials the two modes need the same memory, with the smallest cache:** 42.09 MB of ASTC against 43.38 MB (computed), 47.7 MB against 46.8 and 55.2 MB (measured). With fewer than eight the cache mode needs more: 4.5 times as much with one material, 1.7 times with four. With the larger caches it needs 1.6 times (1,256 tiles) and 2.6 times (2,512 tiles) as much as ASTC at eight materials.
- **So this scene, which stops at eight, shows no memory saving.** What follows is arithmetic from the measured-and-computed sizes above, not a run: a material costs 5.26 MB as ASTC (the mean of these eight) and 2.41 MB as codec A, so each one more saves 2.85 MB, and the cache is a fixed cost.

| Cache | Computed size of the cache, 8 materials | Cache mode is smaller than ASTC from | At 64 materials: ASTC, cache mode, ratio |
|---|---|---|---|
| 628 tiles | 23.8 MB | 9 materials | 337 MB, 193 MB, 1.74x |
| 1,256 tiles | 46.4 MB | 18 materials | 337 MB, 215 MB, 1.57x |
| 2,512 tiles | 90.1 MB | 35 materials | 337 MB, 258 MB, 1.30x |

- More than 8 materials in one cache also needs more than 3 bits for the material in the feedback picture; that is not built.
- The earlier arithmetic said 1.9x at 64 materials with a 21 MB cache (r1654, with the two-decoder files and its own ASTC sizes). With these eight materials and the same cache size it is 1.74x. With the cache that holds the picture in every view tried here it is 1.30x.

### What the picture costs (u0041)

The picture of the cache mode against codec A decoded at load into ordinary textures (the "full decode"), hardware trilinear, 1920x1080, 8-bit RGB values. floor and walls: after 200 frames on the still view from an empty cache. walk: 600 frames from an empty cache, every second frame scored, the first 30 frames left out as the cold start. "On a coarser level" is the share of the surfaces' pixels where a coarser mip level stands in for a tile that is not in the cache.

**floor.** The view wants 447 tiles with one material and 609 to 629 with two to eight. Every cache size holds that. No pixel is on a coarser level, for every N. The picture is 56.1 to 58.1 dB from the full decode, with a largest difference of 10 of 255 (18 in the two rows where the 628-tile cache is exactly full and keeps swapping tiles). That is not as close as on a wall that faces the camera (1 of 255): at a slant the cache's own mip-level formula and the hardware's do not agree everywhere.

**walls.** The view wants 320, 640, 1,168 and 2,336 tiles with 1, 2, 4 and 8 materials: every material on screen needs its own tiles.

| Materials | 628 tiles: on a coarser level, PSNR | 1,256 tiles | 2,512 tiles |
|---|---|---|---|
| 1 | 0%, 63.5 dB | 0%, 63.5 dB | 0%, 63.5 dB |
| 2 | 2.2%, 57.6 dB | 0%, 62.0 dB | 0%, 62.0 dB |
| 4 | 58.4%, 51.1 dB | 0%, 62.7 dB | 0%, 62.7 dB |
| 8 | 92.3%, 47.0 dB | 58.0%, 49.1 dB | 0%, 62.5 dB |

Where the cache holds the view, the largest difference from the full decode is 1 to 4 of 255. Where it does not, the tiles that have no slot wait (1,708 of them with eight materials and 628 tiles) and level 2 stands in for level 1. The view is close to level 2, so the picture stays at 47 dB or better.

**walk.**

| Materials | 628 tiles: mean on a coarser level, lowest PSNR, all scored frames together | 1,256 tiles | 2,512 tiles |
|---|---|---|---|
| 1 | 36%, 32.6 dB, 34.5 dB | 0%, 64.2 dB, 64.4 dB | 0%, 64.2 dB, 64.4 dB |
| 2 | 56%, 19.7 dB, 31.1 dB | 0.33%, 30.3 dB, 44.4 dB | 0.05%, 31.7 dB, 50.2 dB |
| 4 | 57%, 19.7 dB, 32.4 dB | 0.33%, 31.4 dB, 46.6 dB | 0.33%, 31.4 dB, 46.6 dB |
| 8 | 58%, 19.7 dB, 31.7 dB | 0.33%, 31.7 dB, 47.2 dB | 0.33%, 31.7 dB, 47.2 dB |

- The view wants up to 928 tiles of one material and up to 1,195 when two are in view. The 628-tile cache never holds it: more than half of the pixels are on a coarser level all the time, and it decodes and drops 10,000 to 13,000 tiles in the 600 frames. Its worst frame is 19.7 dB.
- With 1,256 tiles and more the view fits. What is left is the moment a new wall comes into view: it needs some hundreds of tiles, the budget is 32 a frame and coarse levels go first, so for some frames the new wall is on a coarse level. At most 1.6% of the pixels, but the worst frame is 30 to 32 dB. With one material nothing new comes into view and the picture stays at 64 dB.

### Frame time (u0044, u0045, u0046)

Built player, 1920x1080, vsync off, labels off. Wall-clock ms per frame as in the first scene: until the GPU has finished 600 frames, divided by 600, after 200 frames that do not count; frames follow each other with no pause in every row, so the GPU is busy in every row and no row is a light pass after an idle moment. Five rounds per run. Each cell: the median of the three run medians, and the lowest and highest of the three. Every cache row starts from an empty cache. The last column is the CPU time inside the cache's step (readback, tile manager, queueing the decode and the feedback draw), as the range of the run medians over the three cache sizes.

| Materials | Arrangement | ASTC | Cache, 628 tiles | Cache, 1,256 | Cache, 2,512 | CPU part of the cache step |
|---|---|---|---|---|---|---|
| 1 | floor | 0.14 (0.13 to 0.15) | 0.37 (0.32 to 0.38) | 0.32 (0.31 to 0.34) | 0.33 (0.33 to 0.35) | 0.15 |
| 1 | walls | 0.12 (0.12 to 0.14) | 0.38 (0.35 to 0.39) | 0.38 (0.38 to 0.49) | 0.33 (0.33 to 0.39) | 0.18 |
| 1 | walk | 0.15 (0.14 to 0.17) | 0.56 (0.55 to 0.56) | 0.43 (0.41 to 0.48) | 0.37 (0.32 to 0.39) | 0.18 to 0.20 |
| 2 | floor | 0.18 (0.14 to 0.20) | 0.39 (0.35 to 0.39) | 0.35 (0.32 to 0.37) | 0.48 (0.33 to 0.53) | 0.15 |
| 2 | walls | 0.15 (0.15 to 0.19) | 0.33 (0.33 to 0.33) | 0.35 (0.33 to 0.35) | 0.34 (0.34 to 0.34) | 0.18 to 0.19 |
| 2 | walk | 0.16 (0.13 to 0.17) | 1.36 (1.36 to 1.37) | 1.08 (1.06 to 1.14) | 0.36 (0.35 to 0.40) | 0.18 to 0.33 |
| 4 | floor | 0.14 (0.14 to 0.20) | 0.41 (0.40 to 0.42) | 0.32 (0.32 to 0.32) | 0.37 (0.35 to 0.38) | 0.15 to 0.16 |
| 4 | walls | 0.15 (0.14 to 0.17) | 0.39 (0.38 to 0.39) | 0.37 (0.37 to 0.46) | 0.34 (0.33 to 0.52) | 0.18 to 0.20 |
| 4 | walk | 0.17 (0.15 to 0.22) | 1.40 (1.40 to 1.41) | 1.08 (1.06 to 1.14) | 1.05 (0.96 to 1.07) | 0.28 to 0.34 |
| 8 | floor | 0.11 (0.11 to 0.12) | 0.65 (0.61 to 0.78) | 0.37 (0.34 to 0.39) | 0.38 (0.37 to 0.39) | 0.15 to 0.18 |
| 8 | walls | 0.19 (0.16 to 0.23) | 0.43 (0.42 to 0.44) | 0.41 (0.40 to 0.46) | 0.49 (0.42 to 0.61) | 0.18 to 0.24 |
| 8 | walk | 0.15 (0.13 to 0.15) | 1.50 (1.49 to 1.53) | 1.01 (1.00 to 1.04) | 0.94 (0.91 to 0.97) | 0.21 to 0.40 |

- **ASTC: 0.11 to 0.23 ms in every row.** The number of materials does not show in it.
- **Still camera: the cache costs 0.3 to 0.5 ms**, 1.9 to 3.3 times ASTC, for every number of materials and every cache size. One row is higher: eight materials on the floor with 628 tiles, 0.65 ms (5.7 times): the cache is exactly full and decodes and drops 4.9 tiles a frame for a view that does not move.
- **Walking past new materials: about 1.0 to 1.5 ms**, 6 to 10 times ASTC. The cost is the decode of the tiles that come into view: 8.6 to 10.8 tiles a frame when the cache holds the view, 15 to 18 a frame with 628 tiles, where it also drops as many. With one material (and with two in the 2,512-tile cache, which keeps both) nothing new is decoded after the first pass and the walk costs 0.36 to 0.56 ms.
- **The CPU part is 0.15 to 0.24 ms with a still camera and 0.18 to 0.40 ms on the walk.** That is about half of the frame time of the still rows.
- Single rounds range from 0.10 to 0.63 ms for ASTC and from 0.27 to 1.88 ms for the cache rows. The machine was in normal use.
- An earlier run, u0039, is not used: its ASTC rows had the forced anisotropic filtering, and its tile manager repeated a search that could not succeed (2.3 to 2.8 ms of CPU a frame with 1,000 to 1,700 tiles waiting; 0.22 to 0.24 ms after the fix).

### Against codec A, said plainly

- **No memory saving up to eight materials.** Equal at eight with the smallest cache, worse below, worse with the larger caches.
- **The smallest cache does not hold the picture.** With 628 tiles the walls view has 92% of its pixels on a coarser level at eight materials, and the walk never completes (worst frame 19.7 dB). The cache that holds every view tried here has 2,512 tiles, 90 MB, and breaks even with ASTC at 35 materials by arithmetic.
- **The cache size follows the screen and the view, not the number of materials loaded** (that part of the idea holds), but its worst case is much larger than the prototype's 21 MB: surfaces of different materials that face the camera between two mip levels want up to 4 texels per pixel on the finer level and 1 on the coarser one (arithmetic), and the walls view at 1080p wants 2,336 tiles (measured).
- **Frame time is 2 to 3 times ASTC standing still and 6 to 10 times while new materials come into view.**
- **New materials pop in.** At walking speed the worst frame is 30 to 32 dB even with a large cache.
- **No anisotropic filtering.** The project's quality level forces it on for ordinary textures. Against a full decode filtered that way, the cache's picture of the floor is 29.7 to 35.9 dB (u0037, which ran before the reference was set to plain trilinear); against plain trilinear it is 56 to 58 dB. A game that uses anisotropic filtering gets a softer floor from the cache than from ASTC.
- **Eight materials at most** in this build.

### What I found on the way, many materials

- **A surface's edge could fall back to a coarse level for one pixel column.** At the last pixel before the edge of a surface, the picture pass and the feedback pass can land on different sides of a tile edge (u just above or just below a whole number). Both tiles hold the texels the lookup needs, one of them in its border, but only one had been asked for. The picture pass now takes the neighbouring tile when the wanted one is missing and the lookup is within half a texel of the edge (`Wall.shader`). Before: 0.10% of the pixels on a coarser level and a largest difference of 18 to 53 in walls views that the cache held completely (u0037). After: none, and 2 to 4 (u0041). Mode 6's checks moved a little with it (u0040).
- **The reference had anisotropic filtering.** `anisoLevel = 1` does not mean "off": the quality level "Ultra" forces it on for such textures. Only 0 means never. The first scene's textures (modes 1 to 4) still have 1; its wall faces the camera, where it changes nothing, and its checks compare textures, not pictures at a slant.
- **Freed GPU memory does not come back at once**, and the process's own number moves in 4 MiB steps. See "GPU memory".
- **The tile manager searched for a slot once per waiting tile**, also when the search had just failed. With 1,700 tiles waiting that was 2.3 ms of CPU a frame. One flag fixed it; the tiles chosen are the same.
- **The ASTC picture against the full decode of codec A** was rendered once per arrangement as a check that the ASTC maps are the right way round: 34.9 to 40.6 dB (u0041). They are two codecs of about the same level-0 quality, so they do not agree texel for texel.

### Not done, many materials

- More than 8 materials in one cache, which is where the saving would start.
- A phone. A screen larger than 1080p wants more tiles.
- Anisotropic filtering in the cache mode.
- A policy against the pop-in: asking for tiles ahead of the camera, a larger budget, or showing level L+1 until level L is complete.
- A cache held in a compressed format: done later the same day, see "The compressed cache: tiles stored as ASTC".
- Splitting GPU time from CPU time for the whole frame. Only the cache's own CPU step is timed.

## The compressed cache: tiles stored as ASTC

The many-materials test found that a tile in the cache costs 8 bytes per texel, about eight times ASTC at the same quality, and that this is why the cache pays so late. Here the cache stores its tiles as ASTC 4x4: three maps of 8 bits per texel, 3 bytes per texel. It is mode 7 of the first scene and an option of the second one (key C, or `-astc-cache` for the runs of the built player). The RGBA8 cache is unchanged. Added on the night of 2 Dec 2026.

### The way into an ASTC texture (u0049, u0050, u0051)

A compute shader cannot write into a compressed texture (`astc_4x4_loadstore` and `astc_4x4_render` are false on this machine). Two ways from blocks made on the GPU to an ASTC texture that the hardware samples were tried, with void-extent blocks (one colour each), so that the result can be checked exactly:

- **Direct, and the one in use.** The compute shader writes the blocks into an integer texture (`R32G32B32A32_UInt`, random write), one 128-bit texel per block. `Graphics.CopyTexture` with a region then copies a tile's blocks into the ASTC texture. The source region is counted in blocks and the place in the destination in texels. Every block of three checked rounds of 32 tiles arrived in its slot (u0051). No readback, no added delay: a tile is in the cache in the frame that decodes it.
- **The same call for the whole texture is refused:** "mismatching texture sizes" (51 x 544 against 204 x 2,176). Only the region form works.
- **Readback, not used.** Blocks into a buffer, the buffer read back, `SetPixelData` into a small ASTC texture, a region copy from there (ASTC to ASTC). Also exact (u0051). It costs frames of delay, so it is the fallback for a platform where the direct copy does not exist.
- **Cost of the direct way:** the 32 copies of a frame take 0.21 ms of CPU (mean of 200 rounds). A round of 32 tiles, with the probe's dispatch and a wait for the GPU, took 1.05 ms (0.88 to 2.11; in the editor; u0051).
- **Not tried:** any graphics API but Metal on this Mac. The direct copy is the part of this step that is most likely to differ on another platform.
- `AsyncGPUReadback` refuses an integer texture as its source, so the checks copy the block texture into a buffer first (`AstcProbe.compute`).

### The layout

- A tile keeps its 64 x 64 texels and gets a border of 2 texels (the RGBA8 cache has 1), so that it is a whole number of blocks: 68 x 68 texels = 17 x 17 blocks.
- A slot holds the three maps of a tile side by side, 204 x 68 texels, in ONE ASTC texture: colour; the normal with X in red, green and blue and Y in alpha (the layout of astcenc's normal mode; Z is rebuilt in the shader); AO in red, green and blue with roughness in alpha. A slot is 13,872 bytes; a slot of the RGBA8 cache is 34,848.
- The picture pass takes three filtered reads of that texture per mip level in place of two (`Wall.shader`, keyword `TEXEL_CACHE_ASTC`). The page table, the feedback pass and the tile manager are the same.
- A frame's tiles pass through three small textures of fixed size: two RGBA8 textures for their texels (68 x 2,176) and the integer texture for their blocks (51 x 544), 1.63 MB together. They are counted in every size below.

### The encoder (u0061; first version u0052)

`AstcEncode.hlsl`, used by the kernel `EncodeTiles` of `TexelCache.compute`. Two block forms, both with one partition and a 4x4 weight grid:

- **Colour:** endpoint mode 8 (LDR RGB, direct), 8-bit endpoints, one weight plane, 3-bit weights. The endpoints are the ends of the block's colours along their main axis (four steps of power iteration); each weight is the nearest of the 8 levels a decoder can make.
- **Two channels** (normal; AO with roughness): endpoint mode 4 (luminance and alpha, direct), two weight planes, weights with 6 levels (a trit and a bit each, packed five trits to a byte), 6-bit endpoints. Each channel by itself: its smallest and largest value are the endpoints. A first form with 2-bit weights and 8-bit endpoints was 2.6 to 4.4 dB worse on crops of three materials (a test that is not in the log) and was dropped.

`unity/Checks/astc_blocks.py` is the same encoder in Python with a decoder. Its blocks were decoded by astcenc and compared with its own decoder on random and on real data, and no value differed (a test that is not in the log; the logged check follows). For 12 tiles of each of the eight materials (6 of level 0, 3 of level 1, 2 of level 2, 1 of level 3; `AstcEncodeCheck.Run`, scored by `unity/Checks/astc_tile_check.py`):

- **The GPU's blocks are valid ASTC.** astcenc decodes them, and the hardware's decode of the same blocks differs from astcenc's by at most 1 of 255, on 12.5% of 5,326,848 values. The two round the 16-bit result in different ways.
- **The GPU encoder is the reference encoder:** 64,215 of the 64,800 blocks that could be compared are equal byte for byte (99.10%).
- **Quality, against the tile before the second compression,** PSNR in dB over the 64 x 64 texels of the tiles, with astcenc 4x4 on the same texels:

| Map, all eight materials | GPU encoder | astcenc `-fast` | astcenc `-thorough` | GPU encoder behind `-fast`, per material |
|---|---|---|---|---|
| colour | 40.62 | 45.41 | 46.19 | 1.7 to 7.2 dB |
| normal X and Y | 35.46 | 36.55 | 38.24 | 0.6 to 5.5 dB |
| AO and roughness | 41.73 | 42.84 | 44.80 | 1.2 dB ahead to 4.4 dB behind |

- **Colour is the weak map:** 6.6 dB behind `-fast` on the tiles (35.88 against 42.44) and 7.2 dB on the fabric (39.54 against 46.78). The form has one partition, so a block with an edge between two colours and a third colour has one line to fit them all. astcenc has blocks with two partitions for that.
- **Cost:** 32 tiles in one frame took 2.67 ms with the ASTC cache and 2.20 ms with the RGBA8 cache, wall-clock in the editor until the GPU was done (u0061, mean of 160 rounds).
- **The first version was slower, and much slower with several materials.** It decoded and encoded in one kernel, one thread per block with 16 texels each: 3.65 ms for 32 tiles (u0052). With tiles of several materials in one frame it needed one dispatch per material, and each took about as long as one such thread. The timing runs of that version show it: eight materials on the floor with 628 tiles, where 6 tiles of several materials are decoded per frame, took 4.26 and 4.24 ms a frame (u0056, u0058); the RGBA8 cache took 0.83 (u0057). Now the texels are decoded first, one thread per texel, and the blocks are made in a second step with one dispatch for all tiles: 0.66 and 0.70 ms for that row (u0062, u0063). The blocks of the two versions are the same: all 96 block files of the check are equal byte for byte. So the quality records made with the first version (u0052 to u0055) stand; its timing records (u0056, u0058, u0059, u0060) are replaced.

### What the second compression costs (u0053)

Level 0 of each material as the cache holds it: all 1,024 tiles through the GPU encoder (`AstcEncodeCheck.Level0`), decoded by astcenc, the borders cut away, normal Z rebuilt. All-channel PSNR over the 8 channels against the original, as the headline table scores level 0 (`unity/Checks/astc_cache_quality.py`).

| Material | Codec A's decode | In the ASTC cache | Cost | If the cache used astcenc `-fast`, `-thorough` | ASTC at the decode's quality | ASTC at the cache's quality |
|---|---|---|---|---|---|---|
| hutong_wall | 33.94 | 32.57 | 1.37 | 33.01, 33.36 | 8x8, 5x5, 12x12: 5.61 MB | 8x8, 6x6, 10x10: 4.80 MB |
| acg_tiles101 | 39.93 | 37.02 | 2.91 | 39.42, 39.51 | 5x5, 10x10, 12x12: 5.12 MB | 6x6, 12x12, 12x12: 3.75 MB |
| acg_ground054 | 31.63 | 30.93 | 0.70 | 31.12, 31.24 | 8x8, 5x5, 10x10: 5.89 MB | 10x10, 5x5, 10x10: 5.39 MB |
| acg_woodfloor051 | 44.99 | 43.47 | 1.52 | 44.40, 44.71 | 8x8, 12x12, 10x10: 2.92 MB | 10x10, 10x10, 12x12: 2.43 MB |
| acg_fabric061 | 33.99 | 32.61 | 1.38 | 33.28, 33.63 | 6x6, 5x5, 10x10: 6.99 MB | 8x8, 6x6, 8x8: 5.29 MB |
| acg_rock035 | 30.88 | 29.13 | 1.75 | 29.46, 29.79 | 12x12, 4x4, 12x12: 6.85 MB | 12x12, 5x5, 12x12: 4.84 MB |
| acg_bark012 | 30.33 | 29.15 | 1.18 | 29.71, 29.99 | 8x8, 6x6, 8x8: 5.29 MB | 10x10, 6x6, 10x10: 4.30 MB |
| standin_bricks | 33.34 | 32.65 | 0.69 | 33.05, 33.16 | 8x8, 8x8, 12x12: 3.42 MB | 8x8, 10x10, 12x12: 2.92 MB |

- **The second compression costs 0.69 to 2.91 dB on level 0, median 1.38.**
- **So the ASTC to compare with is smaller.** The baseline is the cheapest `-exhaustive` mix whose level-0 PSNR reaches the picture's quality, the rule of this document. At the quality of what the ASTC cache holds, ASTC needs 33.72 MB for the eight materials, 4.22 MB a material; at the quality of codec A's decode it needed 42.09 MB, 5.26 MB a material. A fifth of ASTC's size is gone, and with it a third of what each material saves (1.80 MB in place of 2.84).
- **Even the best 4x4 encoder costs something.** The columns with astcenc are not runs of the cache: they are codec A's decode compressed by astcenc 4x4 in place of the GPU encoder, to show what a better encoder in the cache could reach. With `-thorough` the cost is still 0.2 to 1.1 dB. With `-fast` it is 0.3 to 1.4 dB, and ASTC at that quality is 37.12 MB for the eight.
- These ASTC mixes were not loaded in Unity. Their sizes are exact (128 bits per block); the ASTC rows of the frame-time table below still show the mixes of the many-materials section.

### The picture (u0054, u0055)

Against codec A decoded at load with hardware trilinear filtering, 1920x1080, 8-bit RGB values of the lit picture. These two records were made with the first version of the kernel; the blocks are the same (see above).

- **First scene, mode 7, complete cache (u0054):** no pixel on a coarser level on the four views. The picture differs from mode 4, as it must: 51.99 dB (the whole wall), 49.76 dB (a corner, between two levels), 42.39 dB (the wall fills the screen) and 42.19 dB (single texels are large). On the corner view by map: colour 56.53, normal 41.92, roughness 57.71, AO 48.33 dB. The normal map carries most of the loss.
- **First scene, moving camera:** the pan is complete at frame 8, as with the RGBA8 cache; the lowest frame is 37.59 dB. The zoom, which wants more tiles than the cache holds, has up to 72% of its pixels on a coarser level; its lowest frame is 37.44 dB.
- **Second scene (u0055, the same rows as u0041):** the share of pixels on a coarser level is the same as with the RGBA8 cache in all 36 rows, to five decimals. The tile manager does not know how a tile is stored.
- **Where the cache holds the view, the picture is 39 to 46 dB** against the full decode: floor 43.35 to 46.23 dB, walls 39.23 to 45.41 dB. The RGBA8 cache had 56 to 64 dB there. This is the second compression, seen in the lit picture.
- **The walk is as before:** with a cache that holds it, the worst frame is 30.0 to 31.5 dB with two or more materials (30.3 to 31.7 with the RGBA8 cache). That is the pop-in of a new wall, not the compression.

### GPU memory (u0065, u0066)

Computed from the formats as before, and measured with Metal's counter for the whole process, one process per cell, two sweeps. 1920x1080. The ASTC column is computed only (see above).

| Materials | ASTC textures at the cache's quality, computed | ASTC cache, 628 tiles: computed; measured | 1,256 tiles | 2,512 tiles |
|---|---|---|---|---|
| 1 | 4.80 | 13.06; 8.1, 20.7 | 21.89; 29.9, 30.0 | 39.20; 47.9, 39.5 |
| 2 | 8.55 | 15.65; 23.2, 19.0 | 24.31; 24.0, 19.8 | 41.78; 46.5, 45.1 |
| 4 | 16.36 | 20.65; 28.4, 28.4 | 29.31; 33.0, 37.2 | 46.79; 47.2, 47.2 |
| 8 | 33.72 | 30.66; 34.3, 25.9 | 39.48; 35.1, 43.5 | 56.80; 53.1, 57.3 |

- **Computed** = latents and weights (2.41 MB a material) + the cache texture (one ASTC 4x4 texture of 2,448 texels across; 8.82, 17.65 and 34.96 MB for one material, 7 more slots for each further one) + the three small textures a frame's tiles pass through (1.63 MB) + the page table and the feedback picture as before.
- **The cache texture is 2.5 times smaller than the RGBA8 one** for the same number of tiles: 35.6 MB against 90.1 MB for 2,512 tiles and eight materials.
- The measured numbers are as coarse as before (steps of 4.19 MB). They agree with the computed sizes to within 9 MB.
- The texture for 2,512 tiles is 14,552 texels high, close to the limit of 16,384. A larger cache needs more slots per row.

### Frame time (u0062, u0063, u0064; u0057)

The built player and the method of the many-materials section: wall-clock ms per frame until the GPU has finished 600 frames, frames back to back, five rounds per run, the run medians. Two runs with the ASTC cache (u0062, u0063) and two with the RGBA8 cache from the same evening (u0057, u0064). Each cell gives the two runs.

| Materials | Arrangement | ASTC textures | RGBA8 cache: 628; 1,256; 2,512 tiles | ASTC cache: 628; 1,256; 2,512 tiles | Tiles decoded a frame, ASTC cache | CPU part, ASTC cache |
|---|---|---|---|---|---|---|
| 1 | floor | 0.11 to 0.15 | 0.30, 0.30; 0.32, 0.30; 0.29, 0.34 | 0.34, 0.29; 0.40, 0.30; 0.29, 0.29 | 0.0, 0.0, 0.0 | 0.15 to 0.15 |
| 1 | walls | 0.11 to 0.14 | 0.31, 0.33; 0.32, 0.33; 0.31, 0.32 | 0.34, 0.35; 0.33, 0.33; 0.34, 0.31 | 0.0, 0.0, 0.0 | 0.18 to 0.18 |
| 1 | walk | 0.13 to 0.18 | 0.56, 0.56; 0.32, 0.32; 0.33, 0.36 | 0.56, 0.56; 0.34, 0.32; 0.40, 0.34 | 1.0, 0.0, 0.0 | 0.18 to 0.21 |
| 2 | floor | 0.12 to 0.14 | 0.31, 0.29; 0.31, 0.35; 0.31, 0.33 | 0.41, 0.31; 0.30, 0.32; 0.30, 0.29 | 0.0, 0.0, 0.0 | 0.15 to 0.15 |
| 2 | walls | 0.11 to 0.34 | 0.35, 0.34; 0.36, 0.37; 0.33, 0.33 | 0.33, 0.34; 0.33, 0.32; 0.36, 0.32 | 0.0, 0.0, 0.0 | 0.18 to 0.19 |
| 2 | walk | 0.13 to 0.16 | 1.41, 1.48; 1.11, 1.09; 0.33, 0.36 | 1.51, 1.52; 1.15, 1.17; 0.36, 0.32 | 14.7, 10.8, 0.0 | 0.18 to 0.31 |
| 4 | floor | 0.11 to 0.14 | 0.48, 0.47; 0.31, 0.34; 0.31, 0.31 | 0.44, 0.43; 0.32, 0.39; 0.32, 0.33 | 2.4, 0.0, 0.0 | 0.15 to 0.16 |
| 4 | walls | 0.13 to 0.14 | 0.39, 0.38; 0.34, 0.34; 0.34, 0.33 | 0.37, 0.39; 0.37, 0.34; 0.35, 0.33 | 0.0, 0.0, 0.0 | 0.18 to 0.20 |
| 4 | walk | 0.14 to 0.17 | 1.47, 1.48; 1.10, 1.09; 0.96, 0.96 | 1.57, 1.60; 1.16, 1.18; 1.02, 1.02 | 15.4, 10.7, 8.8 | 0.25 to 0.31 |
| 8 | floor | 0.11 to 0.18 | 0.83, 0.83; 0.31, 0.45; 0.31, 0.36 | 0.66, 0.70; 0.31, 0.42; 0.29, 0.34 | 4.8, 0.0, 0.0 | 0.15 to 0.21 |
| 8 | walls | 0.14 to 0.23 | 0.45, 0.65; 0.43, 0.44; 0.41, 0.43 | 0.43, 0.44; 0.39, 0.42; 0.34, 0.34 | 0.0, 0.0, 0.0 | 0.19 to 0.24 |
| 8 | walk | 0.15 to 0.20 | 1.59, 1.59; 1.03, 1.08; 0.91, 1.02 | 1.68, 1.72; 1.09, 1.15; 0.95, 1.01 | 18.4, 10.7, 8.6 | 0.25 to 0.36 |

- **Still camera, nothing decoded: no difference.** Three reads of one ASTC texture cost what two reads of two RGBA8 textures cost: 0.29 to 0.44 ms with the ASTC cache, 0.29 to 0.65 ms with the RGBA8 cache.
- **While tiles are decoded, the ASTC cache costs 2% to 7% more:** 0.95 to 1.72 ms on the walk with two or more materials, against 0.91 to 1.59 ms. By the tile: 0.076 ms with the ASTC cache (0.068 to 0.080) and 0.070 ms with the RGBA8 cache (0.058 to 0.076); that is the walk minus the still floor, by the tiles decoded per frame, in the four rows where the cache holds the view.
- **The CPU part is the same**, 0.15 to 0.36 ms: the 32 copies of a full budget are 0.2 ms of it at most (u0051), and a frame of the walk has 9 to 18.
- **Against the ASTC textures the cache mode is where it was:** 1.7 to 3.3 times with a still camera, 5.7 to 10.9 times while new materials come into view (ASTC textures: 0.11 to 0.34 ms in these four runs).
- **First scene, mode 7 against mode 6 (u0067, u0068):** 0.33 and 0.28 ms against 0.31 and 0.27 ms with a still camera; 0.31 and 0.30 ms against 0.29 and 0.29 ms on the pan path, where 1.2 tiles are decoded per frame. ASTC at the same quality: 0.12 to 0.15 ms. Two earlier runs of this scene, u0059 and u0060, used the first version of the kernel (0.39 and 0.40 ms on the path).

### The break-even

Computed sizes (`unity/Checks/astc_cache_breakeven.py`), the ASTC cache against ASTC textures at the quality of what the cache holds. MB.

| Materials | ASTC textures | ASTC cache, 628 tiles | 1,256 tiles | 2,512 tiles |
|---|---|---|---|---|
| 1 | 4.80 | 13.06 | 21.89 | 39.20 |
| 2 | 8.55 | 15.65 | 24.31 | 41.78 |
| 4 | 16.36 | 20.65 | 29.31 | 46.79 |
| 8 | 33.72 | 30.66 | 39.48 | 56.80 |

- **With eight materials the smallest cache is now under ASTC:** 30.66 MB against 33.72 MB, 1.10 times smaller. That cache does not hold the picture: 92% of the walls view is on a coarser level with it, as before. The cache that holds every view tried, 2,512 tiles, makes the mode 1.7 times LARGER than ASTC at eight materials (56.80 against 33.72 MB). With the RGBA8 cache it was 2.6 times larger.
- **So up to eight materials there is still no memory saving with a cache that holds the picture.** What follows is arithmetic from the sizes above, not a run: a material costs 4.22 MB as ASTC at this quality and 2.41 MB as codec A, so each one more saves 1.80 MB.

| Cache | Size of the cache, 8 materials | Cache mode smaller than ASTC from | At 64 materials: ASTC, cache mode, ratio | The same for the RGBA8 cache (at the decode's quality) |
|---|---|---|---|---|
| 628 tiles | 11.1 MB | 7 materials | 270 MB, 172 MB, 1.57x | 23.8 MB, from 9, 1.74x |
| 1,256 tiles | 19.9 MB | 12 materials | 270 MB, 180 MB, 1.50x | 46.4 MB, from 18, 1.57x |
| 2,512 tiles | 37.3 MB | 22 materials | 270 MB, 198 MB, 1.36x | 90.1 MB, from 35, 1.30x |

- **The break-even of the cache that holds the picture moved from 35 materials to 22, not to a few.** The cache is 2.4 times smaller (37.3 against 90.1 MB), but the comparison is now at a lower quality, where ASTC is a fifth smaller and each material saves a third less.
- **At 64 materials the ratio hardly changes** (1.36x against 1.30x for the large cache), and for the small caches it is lower than before, because there the cache was already a small part of the total and the lower saving per material counts more.
- **If the comparison is not made at equal quality** (the ASTC cache against ASTC at the quality of codec A's decode), the numbers look much better: smaller from 4, 8 and 14 materials, and 1.96x, 1.87x and 1.70x at 64. That is not a fair statement: the picture of the ASTC cache is 0.7 to 2.9 dB worse on level 0 than that ASTC.
- **With an encoder as good as astcenc `-fast`** (arithmetic on the simulation of u0053, not a run): smaller from 6, 10 and 18 materials; 1.73x, 1.65x and 1.50x at 64.

### Larger blocks, arithmetic only

Not built. The size of a slot with three maps, a border that makes the tile a whole number of blocks, and the cache for 2,512 tiles and eight materials (2,568 slots):

| Block | Tile with border | Bytes per slot | Cache | Against the RGBA8 slot |
|---|---|---|---|---|
| 4x4 (built) | 68 x 68 | 13,872 | 35.6 MB | 2.5 times smaller |
| 6x6 | 66 x 66 | 5,808 | 14.9 MB | 6.0 times smaller |
| 8x8 | 72 x 72 | 3,888 | 10.0 MB | 9.0 times smaller |

The same trade would apply again, and harder: 6x6 is 3.56 bits per texel for each map. For four of the eight materials the ASTC baseline itself needs 5x5 or 4x4 for the normal at the decode's quality (5.12 or 8 bits per texel), so 6x6 tiles would hold the normal well below that. The second compression would cost more than the 0.7 to 2.9 dB of 4x4, and the ASTC to compare with would be smaller again. A real-time encoder for 6x6 also needs weight grids smaller than the block, which this one does not have. Whether the cache then wins at equal quality cannot be said from arithmetic.

### Against codec A, said plainly

- **The compressed cache did not bring the break-even to a few materials.** With a cache that holds every view tried, it is 22 materials by arithmetic, from 35. Up to eight materials, measured as computed sizes, the mode is still larger than ASTC with that cache.
- **The reason is the comparison at equal quality.** Storing the tiles as ASTC makes the picture 0.7 to 2.9 dB worse on level 0, and ASTC textures of that lower quality are a fifth smaller. A codec that is then compressed again into the very format it competes with gives back part of its advantage.
- **The encoder here is behind astcenc,** by 4.8 dB on colour over the eight materials and by about 1 dB on the other two maps (against `-fast`). A better one helps (18 materials by arithmetic) but does not change the order of the result: with astcenc `-thorough` in the cache, level 0 is still 0.2 to 1.1 dB under the decode.
- **What did work:** the tiles go from the compute shader into an ASTC texture with no readback and no delay; the cache texture is 2.5 times smaller; the frame costs the same with a still camera and 2% to 7% more while tiles are decoded.
- The pop-in, the missing anisotropic filtering and the limit of eight materials are as in the many-materials section. Nothing here changes them.

### What I found on the way, compressed cache

- **`Graphics.CopyTexture` copies from an integer texture into a compressed one, but only with a region.** The whole-texture form compares the sizes in texels and refuses.
- **One thread per block was the wrong grain.** 289 threads that each decode 16 texels take as long as one thread does, whatever the number of tiles, and with one dispatch per material that time is paid per material. One thread per texel for the decode and one per block for the encode fixed it (see "The encoder").
- **The six-level weights need the trit packing and a table for the order of the stored numbers** (level 0, 1, 2, 3, 4, 5 is stored as 0, 2, 4, 5, 3, 1). The table of 243 trit codes in `AstcEncode.hlsl` comes from running the decoding rule of the specification backwards (`astc_blocks.py`).
- **astcenc writes the top 8 bits of the 16-bit result into an 8-bit picture; a GPU hands the sampler the 16-bit result as a fraction.** The two differ by 1 on an eighth of the values. Neither is wrong.
- **The second compression moves the baseline.** I expected the smaller cache to be the whole effect. A third of the saving per material went with the quality.
- Unity adds entries for iPhone icons to `ProjectSettings.asset` on every batch run since the iOS module was installed. The file was restored each time.
- **The repo's ignore file hides any folder named `tools`, in any place and in any case** (the line `tools/` for the astcenc download, on a file system that does not tell upper case from lower). The Python checks were first in `unity/Tools/`; they are in `unity/Checks/` now. The records u0052, u0053 and u0061 still name the old folder.
- **The uncompressed cache is unchanged by this step:** the mode 6 check, run again at the end (u0069), has the same counts as u0040, frame for frame.

### Not done, compressed cache

- Any platform but Metal on this Mac. No phone.
- An encoder with two partitions, or any search over block modes. Block sizes larger than 4x4.
- The ASTC baseline at the cache's quality loaded in Unity: its sizes are computed, its frame time is not measured.
- More than eight materials: the break-even is arithmetic.
- The many-materials pictures (`results/figures/unity/many/`) were not taken again with the ASTC cache.

## On an iPhone

The second scene (one to eight materials, one cache) as an iOS player on an iPhone 17 Pro Max, iOS 27.2.1, at the screen's own size, 2868x1320 at 120 Hz. One round, about six minutes, started from the Mac (`scripts/unity_phone.py run -rounds 1 -coolwait 600`). Records ui0001 to ui0003 in `results/phone/iphone17promax_unity.jsonl`; table `results/figures/unity_phone_table.md` (`scripts/unity_phone_report.py`). The phone was cool at the start (thermal state nominal) and reached "fair". Code: `ManyDemoPhone.cs` (the three parts of the run), `IosBuild.cs` (the build), `Plugins/iOS/GreybrickDevice.mm` (thermal state, low power mode, calls).

- **Frame rate.** On the screen the player holds 120 Hz in all 30 rows: ASTC textures and the cache in four forms (628 or 2,512 tiles, RGBA8 or ASTC 4x4), with 1 and with 8 materials, floor, walls and walk. No frame interval is above 1.5 times 8.33 ms. The 99th percentile is 8.5 to 10.5 ms.
- **GPU time, back to back off screen.** ASTC: 0.35 to 0.90 ms per frame. Cache, still camera: 1.2 to 4.4 ms, which is 3.1 to 7.8 times ASTC. Cache, camera moving along the walls from an empty cache: 1.9 to 9.8 ms, 3.4 to 10.9 times ASTC. At 120 Hz a frame has 8.33 ms, so the moving cases with 2 or more materials and the small cache take all of it.
- **Dropped tiles.** A still floor with 2 or more materials asks for more than the 628-tile cache holds (3.6 to 5.7 tiles dropped per frame). In the walk, the 2,512-tile cache drops 8.6 tiles per frame with 4 and 8 materials, and the small one 12 to 16.
- **The picture.** At this screen size the walls view is not complete in the 2,512-tile cache after 2,000 steps. The cache picture is 36.6 dB (walls) and 40.5 dB (floor) from the picture with the ASTC textures. The ASTC 4x4 cache is 41.0 and 44.1 dB from the RGBA8 cache.
- **An earlier run of three rounds** heated the phone to the thermal state "serious" in its nine minutes of back-to-back frames, and its record was not kept. One round stays at "fair".
- **Not measured:** Unity's GPU frame time on the screen is in the records but not in the table. For the cache rows it is near or above the frame interval while no frame is late, so on this device it is not GPU work alone. No power draw, no other phone.

## The second recipe, v2, in Unity

The second recipe (v2: two layers of grids, a 64,48,32 decoder for mip levels 0 and 1 and a second one for the smaller levels, 4.60 bpp) runs in both scenes. The first recipe is still the default. Everything in the sections above is the first recipe.

### What is new in the code

- `CodecFile.cs` reads the v2 file (`ntc/mip_layers_container.py`): `latents.bin`, `weights.bin` and `weights_far.bin`. The latents go to the GPU as the file's own stream of bits, 32 per `uint`, so the GPU holds the file's size (2.44 MB for the wall with its weights as 32-bit floats, against 2.41 MB for the first recipe).
- `CodecDecodeV2.hlsl` is the v2 decoder, with the same interface as `CodecDecode.hlsl`. The keyword `CODEC_V2` picks it in `CodecDecode.compute`, `TexelCache.compute` and `Wall.shader`; `CodecDecoder.Bind` turns it on for a v2 file. The first recipe's decoder is not changed.
- The wall scene takes the file with `-codec hutong_wall_v2`, the many-material scene the set with `-materials materials_v2`.
- The loops of the v2 decoder carry `[loop]`. Without it the per-pixel variant of `Wall.shader` did not compile in Unity's limit of ten minutes; with it it compiles in under a second and gives the same values.

### Checks

1. **Loader (u0071, u0078).** The stream of latent bits (594,195 `uint`s), the 16,688 weights and the 2,410,151 counted bytes equal what Python computed from the trained model (`scripts/unity_export.py v2`).
2. **Decoder against PyTorch (u0074, u0078).** All 12 levels, every value: 821 of 44,739,240 values differ, each by 1 of 255. Level 0 against the original: 34.9027 dB in Unity, in PyTorch and in r2116. ASTC of the same quality in the scene is 33.96 dB at 10.71 bpp.
3. **Texel cache (u0075, u0076).** Complete views against decode at load: largest difference 1 of 255 (RGBA8 cache), no pixel on a coarser level. The moving-camera rows give the same tiles decoded and dropped as the first recipe (u0077), because the cache does not depend on the decoder.
4. **The first recipe after the change (u0072, u0073, u0077).** Loader, decoder and cache checks give the same counts and scores as before, value for value (828 values differ from PyTorch).
5. **Many materials (u0085, u0086).** The shared cache with 1, 2, 4 and 8 materials of the v2 set passes for the RGBA8 cache and for the ASTC cache.

### The v2 set of eight materials (u0084)

The frozen v2 on the eight development materials, seed 0, trained on the Mac (r2116, r2149 to r2155; 24 to 25 minutes each on the M5 Pro). Level 0 is 0.47 to 2.75 dB above the first recipe's files on all eight. The ASTC baseline "of the same quality" is therefore larger: 8.2 to 16.4 bpp per material, 12.8 bpp on average, against 10.0 for the first recipe.

| 8 materials | first recipe | v2 |
|---|---|---|
| Codec A files | 18.3 MiB | 18.4 MiB |
| ASTC of the same quality | 40.1 MiB | 51.3 MiB |
| ASTC over codec A, per material | 1.22x to 2.92x | 1.78x to 3.56x |

GPU memory in the built player (u0093; the first recipe is u0048), computed from the formats and, in brackets, measured as the growth of `MTLDevice.currentAllocatedSize`:

| 8 materials, MB | first recipe | v2 |
|---|---|---|
| ASTC of the same quality | 42.1 (47.7) | 53.8 (55.8) |
| Texel cache, 628 tiles | 43.4 (46.8) | 43.6 (47.0) |
| Texel cache, 2,512 tiles | 109.6 (116.5) | 109.9 (129.3) |

With v2 and the small cache, the cache mode needs less GPU memory than ASTC of the same quality at eight materials: 43.6 against 53.8 MB computed. The cache did not get smaller; ASTC needs more to reach v2's quality. With the large cache the cache mode still needs twice as much as ASTC. The small cache drops tiles when many materials are in view, as before.

### Timing on the Mac (built player, 1920x1080)

The wall scene, two runs per recipe in one session (u0079 to u0082), ms per frame:

| | first recipe | v2 |
|---|---|---|
| Decode at load, all 12 levels | 56 to 71 | 56 to 74 |
| Per pixel, level 0 | 142, 166 | 149, 141 |
| Texel cache, still | 0.202 | 0.202 |
| Texel cache, moving | 0.272, 0.271 | 0.277, 0.279 |
| ASTC texel cache, moving | 0.292, 0.291 | 0.300, 0.300 |

The many-material scene, three runs per recipe (u0087 to u0092). The Mac was in use, and the rows under 0.6 ms move by a factor of two between runs, so only the heavy rows can be compared: eight materials with the camera walking.

| 8 materials, walk, ms per frame | first recipe | v2 |
|---|---|---|
| Cache of 628 tiles | 1.55 to 1.59 | 1.62 to 1.66 |
| Cache of 1,256 tiles | 1.01 to 1.02 | 1.07 to 1.18 |
| Cache of 2,512 tiles | 0.87 to 0.89 | 0.94 to 1.04 |

v2 costs 2% to 3% more in the wall scene and 4% to 17% more in the walk with eight materials. In the Metal benchmark the two recipes cost the same (r2117 to r2134, within 3%). The Unity decoder of v2 is written to be read: plain loops, and a bit reader that handles any cell size with up to two reads. The difference is in that code, not in the multiply count, which is the same.

### On the iPhone (ui0004 to ui0015)

The many-material scene on the iPhone 17 Pro Max, as in the section above, one round per run, four runs in one evening: v2 then the first recipe, and later the first recipe then v2. Every run started at the thermal state "nominal"; the second run of each pair reached "fair".

- **120 Hz holds with v2.** All 18 on-screen rows of both v2 runs have no late frame, the same as the first recipe.
- **The run that came second was slower, whatever it was:** by 14% (median of the rows) in the first pair and 17.5% in the second, also in the ASTC rows that do not use the codec.
- **With both orders added, v2 over the first recipe:** the 24 cache rows have a median of +1.8% (range -4.3% to +35.8%), and the 12 ASTC rows +0.7%. Four cache rows are above +5%, all with one or two materials: the walk with one material (+12% and +36%) and the floor with two (+9% and +12%). Seven rows are below zero. With eight materials in the walk it is +4%.
- **The cache check passes** on the phone for both sets.

So on the phone the two recipes cost the same within what two pairs can show, and a comparison of two things that run one after the other on a phone needs both orders.

### Not done, v2

- The on-screen labels of the many-material scene and the screenshots are the first recipe's.
- One seed per material. The Unity timing has no GPU clock control, and the Mac was in use.
- The v2 decoder in Unity is not tuned for speed.

## The recipe v3c in Unity

v3c is v2 with finer grids for mip levels 4 and smaller: from the third pair of levels on, the grids of the first layer have twice the side. Its decoder is v2's at every level (64,48,32). So the wall scene reads a v3c file with the v2 decoder and one new value. The file here is the hutong wall, seed 0, trained on the Mac with the frozen loop (r2378): 4.672 bpp for the chain, 34.92 dB at level 0, and 49.62 dB at level 4 where the v2 file has 40.21.

### What is new in the code

- `CodecFile.cs` reads `fine_from` of a layer and gives the grid sides from it. It accepts a file as v3c when the first layer has `fine_from: 2` and the rest is v2. It refuses a file whose second decoder has another size than the first, so it does not read v3, v3s or v3sc.
- `CodecDecodeV2.hlsl` has one new uniform, `Layer0FineFrom` (0 = v2). A cell of a finer grid can cover half a texel, so the decoder now counts positions in half texels, with integers. For a v2 file it computes the same cells as before.
- The wall scene takes the file with `-codec hutong_wall_v3c`. `scripts/unity_export.py v3c` writes it and the PyTorch decode for the check (u0094).

### Checks

1. **Loader (u0096).** The stream of latent bits (604,025 `uint`s), the 16,688 weights and the 2,449,472 counted bytes equal what Python computed from the trained model.
2. **Decoder against PyTorch (u0096).** All 12 levels, every value: 696 of 44,739,240 values differ, each by 1 of 255; levels 6 to 11 are identical. Levels 0 to 5 against the original: 34.9208, 37.9814, 36.9603, 41.5403, 49.6164 and 51.018 dB in Unity, the same as in PyTorch (u0094, u0097).
3. **Texel cache (u0098, u0099).** Complete views against decode at load: largest difference 1 of 255 (RGBA8 cache), no pixel on a coarser level. The moving-camera rows give the same tiles decoded and the same shares on a coarser level as v2 (u0075, u0076). The ASTC cache is 51.95 dB from decode at load in the wall view (v2: 51.91).
4. **Decode in every pixel (u0100).** The per-pixel mode against decode at load, three views at 1920x1080: largest difference 1 of 255.
5. **v2 after the change (u0095).** Loader and decoder give the same counts and scores as u0078, value for value (821 values differ from PyTorch).

### Timing on the Mac (built player, 1920x1080)

The wall scene, two runs per recipe in one session, in the order v2, v3c, v3c, v2 (u0101 to u0104), ms per frame:

| | v2 | v3c |
|---|---|---|
| Decode at load, all 12 levels | 58 to 76 | 60 to 72 |
| Per pixel, level 0 | 157, 149 | 155, 152 |
| Per pixel, between two mip levels | 311, 292 | 313, 293 |
| Texel cache, still | 0.236, 0.343 | 0.350, 0.214 |
| Texel cache, moving | 0.293, 0.362 | 0.341, 0.327 |
| ASTC texel cache, moving | 0.301, 0.361 | 0.358, 0.306 |

In the heavy rows (decode in every pixel) v3c and v2 are within 2% in each pair of runs that followed each other. The rows under 1 ms show no difference that these runs can carry: the second run of v3c is below the second run of v2, and the first is above the first. The Mac was in use for a part of the session, and the rows that do not use the codec moved too (ASTC of the same size, still: 0.116 and 0.188 ms in the two v2 runs).

In the Metal benchmark v3c costs what v2 costs (`experiments/p34_v3c_shader.py`, r2459 to r2538): the least frame time of the two is within 0.1% in all four scenes.

### Not done, v3c

- The many-material scene has no v3c set (the six other development materials have no v3c file on this Mac). Not on the phone.
- The timing above is two runs per recipe on a Mac that was in use for a part of the session.
- v3, v3s and v3sc need a second decoder size in the shader.
- The check of the ASTC cache logs `Graphics.CopyTexture called with negative destination coordinate` six times in the editor. This is a defect of mode 7 that was known before v3c: a tile can get a slot and lose it in the same step. The check passes with it.

## What I found on the way

- **Unity refuses integer textures for sampling here** (`R16_UInt`, `R32_UInt`; u0020). The latents go in a `uint` buffer (结构化缓冲区). That is also the simpler choice: codec A never needs hardware filtering of the latents, because the decoder reads the four neighbours itself.
- **Unity's GPU timer was not usable.** `SystemInfo.supportsGpuRecorder` is false on Metal (u0020). `FrameTimingManager.gpuFrameTime` reported 0.7 to 2.6 ms for the uncompressed modes (run medians, u0010 to u0014). The wall-clock time of the same modes, with the final method, is 0.19 to 0.26 ms (u0018, u0019, u0024). So it is not used.
- **With vsync off the CPU can queue frames faster than the GPU draws them.** Counting frames without waiting for the GPU gave a wrong per-pixel time (u0017: 8 ms where the real cost is about 350 ms). The timing now waits for the GPU.
- **Copying the decoded textures into read-only textures showed no gain** in u0013 and u0014, where the row "Codec A" was the copy. Those runs used the earlier method (no wait for the GPU) and the comparison was not repeated with the final one. The copy was dropped as unproven, not as disproven.
- **`header.json` says `"posenc": false`, but the chain codec always uses the positional encoding.** The decoder follows `ntc/mips.py`.
- **Noticed, not changed, from reading the code only:** the ASTC normal map is encoded in astcenc's normal mode (X in RGB, Y in alpha). The ASTC row of `shader/chain_bench.swift` reads `.g` and `.b` as Y and Z. That bench is used for timing only, so no number depends on it.

## Earlier runs

| Runs | What | Status |
|---|---|---|
| u0001, u0002 | env check | repeated as u0020, which adds ASTC 5x5; the other flags are the same |
| u0003, u0005 | export | u0003 had the codec file only; u0005 added ASTC; u0007 has the same content as u0005, written after the reference chain moved into `StreamingAssets` |
| u0004 | loader check | repeated as u0021 on the final code, same result |
| u0006, u0008, u0015 | quality check | repeated as u0022 on the final code. Codec A and ASTC scores are the same in all four; u0006 predates the exact reference mips for the Original mode. The decode time these runs record in the editor is not quoted |
| u0016 | per-pixel picture check | repeated as u0023 on the final code, same result |
| u0009 to u0014, u0017 | timing | measured with `FrameTimingManager` or without waiting for the GPU. They are quoted only as evidence of those problems, plus the decode time of u0009 |
| u0025 | texel cache check | the first version of the check: the pan path had 240 frames (no tile was dropped in that time) and no PSNR was recorded. Repeated as u0026; the complete-cache counts are the same in both |
| u0030, u0031, u0032 | loader check, quality check, per-pixel picture check | checks 1 to 5 again after mode 6 went in: the same results as u0021, u0022, u0023 |
| u0037 | many-materials check | the first run: the reference textures still had the forced anisotropic filtering and the picture pass had no neighbour lookup. Quoted only for those two findings. Repeated as u0041 |
| u0038, u0042, u0043 | many-materials memory | two ways to measure that did not work (several configurations in one process; one read per state). Repeated as u0047 and u0048 |
| u0039 | many-materials timing | ASTC with forced anisotropic filtering, and the tile manager before its fix. Repeated as u0044, u0045, u0046 |
| u0033, u0034, u0035 | loader check, quality check, texel cache check | again after the latents were packed tightly on the GPU and the cache was changed to hold several materials: the same results as u0021, u0022 and u0026, value for value |
| u0049, u0050 | ASTC path check | two earlier runs of the check while it grew: u0049 did not read the result of the direct region copy, u0050 did not time it. Repeated as u0051, with the same results where they overlap |
| u0052 | ASTC encode check | the first version of the encode kernel (one thread per block). Its blocks and all its scores are the same as in u0061; only its time for 32 tiles is replaced |
| u0056, u0058 | many-materials timing, ASTC cache | the first version of the encode kernel. Quoted only for the slow row with several materials. Repeated as u0062 and u0063 |
| u0059, u0060 | timing, first scene with mode 7 | the first version of the encode kernel. Repeated as u0067 and u0068 |

## Code map

| File | What it does |
|---|---|
| `scripts/unity_export.py` | Copies the codec file, the ASTC baseline and the reference mip chain into the Unity project; writes the PyTorch decode and the hashes for the checks. `materials`: the eight codec A files and their same-quality ASTC chains for the second scene |
| `Assets/Scripts/CodecFile.cs` | Loader: header, grid layout, latents (one `uint` per cell for the loader check; two grid-0 cells per `uint` for the GPU), FP16 weights into floats |
| `Assets/Shaders/CodecDecode.hlsl` | The decoder for one texel: 4 grid cells, position values, one-hot mip level, MLP 56 > 64 > 64 > 8 |
| `Assets/Shaders/CodecDecode.compute` | Decode at load: runs the decoder for every texel of one mip level |
| `Assets/Scripts/CodecDecoder.cs` | Uploads latents and weights, dispatches once per mip level, times the decode |
| `Assets/Scripts/AstcFile.cs` | Loads astcenc `.astc` files as GPU textures |
| `Assets/Scripts/MaterialSets.cs`, `MaterialSet.cs` | Build the seven modes and their sizes |
| `Assets/Shaders/Wall.shader` | The wall's material: three texture reads (or the decoder, for mode 5; or the page table and the cache texture, for mode 6), then simple lighting |
| `Assets/Scripts/Demo.cs` | The scene: mode switch, labels, camera, the camera path, the timing run |
| `Assets/Scripts/TexelCache.cs` | The texel cache, for one material (mode 6) or several that share it: the cache texture, the page table, the tile manager, the feedback draw and its readback |
| `Assets/Shaders/TexelCache.compute` | Mode 6: decodes the new tiles of a frame into the cache texture. Mode 7: decodes them into two small textures and encodes them into ASTC blocks |
| `Assets/Shaders/AstcEncode.hlsl` | Mode 7: the two ASTC 4x4 block forms, encoded on the GPU |
| `unity/Checks/astc_blocks.py` | The same encoder in Python, with a decoder and a writer of `.astc` files |
| `unity/Checks/astc_tile_check.py`, `astc_cache_quality.py`, `astc_cache_breakeven.py` | Score the GPU's blocks against astcenc; score level 0 as the ASTC cache holds it and choose the ASTC baseline at that quality; the break-even tables |
| `Assets/Shaders/CacheFeedback.shader` | Mode 6: the feedback pass |
| `Assets/Shaders/TexelCacheCommon.hlsl` | Mode 6: tiles, page table rows and the mip level, shared by the picture pass and the feedback pass |
| `Assets/Scripts/ManyDemo.cs` | The second scene: eight places, three arrangements, ASTC and the shared cache, the memory and timing runs of the built player |
| `Assets/Scripts/GpuMemory.cs` | What Metal has allocated for the process (`MTLDevice.currentAllocatedSize`), through the Objective-C runtime |
| `Assets/Scripts/RunLog.cs` | Appends each measurement to `results/unity_runs.jsonl` |
| `Assets/Editor/*.cs` | Menu "Demo": project settings, scene builder, env check, loader check, quality check, cache check, pictures, player build; `ManyBuild.cs` and `ManyCheck.cs` build and check the second scene; `AstcPathCheck.cs` and `AstcEncodeCheck.cs` (with `AstcProbe.compute`) are the checks of the compressed cache |

## Re-running

```
.venv/bin/python scripts/unity_export.py
U=/Applications/Unity/Hub/Editor/6000.3.14f1/Unity.app/Contents/MacOS/Unity
$U -batchmode -projectPath unity -executeMethod LoaderCheck.Run -quit
$U -batchmode -projectPath unity -executeMethod QualityCheck.Run -quit
$U -batchmode -projectPath unity -executeMethod CacheCheck.Run -quit
$U -batchmode -projectPath unity -executeMethod Shots.Run -quit
$U -batchmode -projectPath unity -executeMethod PlayerBuild.Run -quit
unity/Build/NeuralTextureDemo.app/Contents/MacOS/NeuralTextureDemo -timing -runlog "$PWD/results/unity_runs.jsonl"
```

`Shots.Run` writes 18 pictures of about 2 MB each to `results/figures/unity/`; they are not kept in the repo. The labelled screenshots come from the built app: `NeuralTextureDemo -shots "$PWD/results/figures/unity/screen"`.

The timing run takes about two minutes and opens a window. Close the Unity editor before the batch-mode commands; a project can be open in one editor only.

The second scene. The export needs the trained files `out/p12_6_chain_<key>_d2` of the eight materials and reads `runs_cache/` for the ASTC levels it has; the folder that holds both is its second argument (default: the repo).

```
.venv/bin/python scripts/unity_export.py materials
$U -batchmode -projectPath unity -executeMethod ManyBuild.Scene -quit
$U -batchmode -projectPath unity -executeMethod ManyCheck.Run -quit
$U -batchmode -projectPath unity -executeMethod ManyBuild.Player -quit
A=unity/Build/ManyMaterials.app/Contents/MacOS/NeuralTextureDemo
L="$PWD/results/unity_runs.jsonl"
$A -timing -runlog "$L"
$A -shots "$PWD/results/figures/unity/many"
rm -f /tmp/memrows.jsonl
for n in 1 2 4 8; do
  $A -memory astc -n $n -memrows /tmp/memrows.jsonl -runlog "$L"
  $A -memory latents -n $n -memrows /tmp/memrows.jsonl -runlog "$L"
  for c in 628 1256 2512; do
    last=""; [ $n = 8 ] && [ $c = 2512 ] && last="-memfinish"
    $A -memory cache -n $n -capacity $c -memrows /tmp/memrows.jsonl $last -runlog "$L"
  done
done
```

The memory loop is 20 short runs of the player, one configuration each; the last one logs all rows as one run. `ManyCheck.Run` takes about two minutes, the timing run about two.

The compressed cache. The scripts in `unity/Checks/` need numpy, Pillow and astcenc; `astc_cache_quality.py` also needs PyTorch.

```
$U -batchmode -projectPath unity -executeMethod AstcPathCheck.Run -quit
$U -batchmode -projectPath unity -executeMethod AstcEncodeCheck.Run -quit
.venv/bin/python unity/Checks/astc_tile_check.py
$U -batchmode -projectPath unity -executeMethod AstcEncodeCheck.Level0 -quit
.venv/bin/python unity/Checks/astc_cache_quality.py
.venv/bin/python unity/Checks/astc_cache_breakeven.py
$U -batchmode -projectPath unity -executeMethod CacheCheck.RunCompressed -quit
$U -batchmode -projectPath unity -executeMethod ManyCheck.RunCompressed -quit
$A -timing -astc-cache -runlog "$L"
for n in 1 2 4 8; do for c in 628 1256 2512; do
  last=""; [ $n = 8 ] && [ $c = 2512 ] && last="-memfinish"
  $A -memory cache -astc-cache -n $n -capacity $c -memrows /tmp/memrows_astc.jsonl $last -runlog "$L"
done; done
```

The v3c file of the wall. The export needs the trained file `out/p34_hutong2k_v3c` (`KEY=hutong2k ARMS=v3c .venv/bin/python experiments/p34_v3c_shader.py train`).

```
.venv/bin/python scripts/unity_export.py v3c
$U -batchmode -projectPath unity -executeMethod V2Check.RunV3c -quit
$U -batchmode -projectPath unity -executeMethod QualityCheck.RunV3c -quit
$U -batchmode -projectPath unity -executeMethod CacheCheck.RunV3c -quit
$U -batchmode -projectPath unity -executeMethod CacheCheck.RunCompressedV3c -quit
$U -batchmode -projectPath unity -executeMethod Shots.CheckV3c -quit
```

`AstcEncodeCheck.Run` empties `unity/Build/astc_check/` first, so run `Level0` after it. `AstcEncodeCheck.Mixed` prints the cost of 8 tiles of one material against 8 tiles of 8 materials to the Unity log and logs nothing.

## Not done

- Play mode inside the editor was not run by hand; the built player and the batch-mode checks were.
- No Android build. On the iPhone: one device, one round, the second scene only (see "On an iPhone").
- More than eight materials in one cache: up to eight, the second scene shows no memory saving (see "Many materials, one cache" and its own list of what is not done). With the tiles stored as ASTC the cache is 2.5 times smaller, but the break-even of a cache that holds the picture is still 22 materials by arithmetic (see "The compressed cache: tiles stored as ASTC").
- Mode 6 in the timing run is wall-clock only: GPU time and CPU time are not separated.
- Anisotropic filtering, a second decoder size, and a tilted view like the prototype's ground plane.
