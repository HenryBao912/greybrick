# Unity demo: codec A in a real engine

Built Sun 15 Nov 2026; mode 6 (the texel cache) added 2 Dec 2026. Unity 6000.3.14f1, Metal, Apple M5 Pro. Every measured number below names its run in `results/unity_runs.jsonl` (ids `u....`) or `results/runs.jsonl` (ids `r....`). Sizes that are computed say how. 1 MB = 10^6 bytes.

## What this is, and what it is not

- **It is** proof that codec A runs in a real engine: Unity loads the headline file (r1049), an HLSL compute shader (计算着色器) decodes it, and the result matches the PyTorch decode within GPU rounding.
- **It is not** a new research result. The quality and memory numbers stay the Python ones. The per-frame numbers to quote stay the Metal ones.
- **The honest limit of mode 4:** decode at load (加载时解码) leaves a full uncompressed texture on the GPU. It saves download and file size, not runtime memory. The scene says this on screen.
- **Mode 6 is the texel cache (纹素缓存) in the engine**, ported from the Metal prototype (`shader/cache_demo.swift`): the GPU holds the latents, the weights and one cache texture of fixed size; each texel is decoded once when it comes into view; the hardware filters the cache. Its section is at the end: "Mode 6: the texel cache".
- **The honest limit of mode 6:** this demo has one material. With one material the cache needs more GPU memory than ASTC (27.16 MB against 5.61 MB). The cache does not grow with the number of materials, so the saving can only start when many are loaded, and this demo cannot show that. It also found a view that wants more tiles than the cache holds (see "The cache is too small for a wall between two mip levels").

## How to run it

- **Editor:** Unity Hub > Add project from disk > `unity/`. Open `Assets/Scenes/Demo.unity`, press Play.
- **Built app:** `unity/Build/NeuralTextureDemo.app` (not in git; rebuild with the menu Demo > Build Player).
- **Keys:** 1 to 6 mode, V view (lit, colour, normal, roughness, AO), F vsync on or off, arrows or WASD move, Q and E zoom.
- **First:** `.venv/bin/python scripts/unity_export.py` must have run once on this machine. It copies the files the scene loads and writes the references for the checks.

Screenshots of every mode with the labels: `results/figures/unity/screen/mode_1.png` to `mode_6.png` (taken again on 2 Dec with the six-mode labels).

## The six modes

| Key | Mode | File, full mip chain | Level-0 PSNR | GPU memory this mode needs |
|---|---|---|---|---|
| 1 | Original (uncompressed) | 85.33 bpp, 44.74 MB | reference | 67.11 MB (3 x RGBA8) |
| 2 | ASTC, same size (10x10, 10x10, 12x12) | 4.63 bpp, 2.43 MB | 28.78 dB | 2.43 MB |
| 3 | ASTC, same quality (8x8, 5x5, 12x12) | 10.71 bpp, 5.61 MB | 33.96 dB | 5.61 MB |
| 4 | Codec A, decoded once at load | 4.57 bpp, 2.39 MB | 33.94 dB | 67.11 MB (3 x RGBA8) |
| 5 | Codec A, decoded per pixel every frame | 4.57 bpp, 2.39 MB | as mode 4 | 4.51 MB (latents + weights) |
| 6 | Codec A, texel cache | 4.57 bpp, 2.39 MB | as mode 4 | 27.16 MB (latents + weights + cache) |

- Sizes: u0007 (export) and u0022. PSNR: measured in Unity by reading the textures back from the GPU, u0022.
- ASTC is astcenc `-exhaustive` (the P13 files), the same baseline the headline quotes. Block sizes are for colour, normal, packed.
- GPU sizes are computed from the texture formats, not read from a profiler.
- Mode 5's 4.51 MB is computed: (1,118,481 cells + 8,328 weights) x 4 bytes. It is larger than the 2.39 MB file because each grid cell sits in one `uint`; grid 0 needs only 16 of those 32 bits.
- Mode 6's 27.16 MB is computed (u0026): latents and weights 4.51 MB as mode 5, the cache texture 22.51 MB (2508 x 1122 texels, two RGBA8 textures: 635 slots of 66 x 66), the page table 0.009 MB, the feedback picture 0.13 MB at 1920x1080.
- The column is what each mode needs by itself. The demo keeps all six loaded so that switching is instant, about 174 MB in total.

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

All five checks were re-run after the last code change of 15 Nov. Checks 1, 2, 3, 4 and 5 were run again on 2 Dec after mode 6 went in (u0030, u0031, u0032): the same counts and scores, value for value. The checks of mode 6 are in its own section.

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

Run in batch mode with `CacheCheck.Run`, 1920x1080 pictures, 8-bit RGB values.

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
| pan: 0.6 m from the wall, over the whole wall, at most about 7 texels per frame, 600 frames | 8 | at most 1.02% of the pixels on a coarser level, in 83 of 592 frames; mean 0.05% in the second half; lowest PSNR against mode 4 38.8 dB | 993, 365 |
| zoom: from 2.6 m to 0.9 m in 120 frames | 10 | up to 87.5% of the pixels on a coarser level; mean 46% in the second half; lowest PSNR against mode 4 39.0 dB | 1,120, 492 |

After each path the camera holds still for 30 frames. The picture is then complete again (after 0 and 2 frames) and differs from mode 4 by at most 1 of 255.

### The cache is too small for a wall between two mip levels

The zoom path is the important result of this port. From frame 52 to the end of the move the view wants more tiles than the 628 the cache holds, up to 1,344 in one frame: every tile of levels 0, 1 and 2 of the material. The reason is plain arithmetic. A trilinear lookup between level L and level L+1 needs both. When the surface faces the camera, the finer level has up to 4 texels per screen pixel and the coarser one up to 1. The prototype's cache size came from its ground-plane view, where most of the screen sees the plane at a slant and one pixel needs far fewer texels (1.10 per pixel in `scripts/cache_sim.py`).

What the loop does then is the right thing, and the picture stays usable: coarser levels are decoded first, so level 1 is complete and stands in for the level-0 tiles that have no slot. At the worst frame for the count (87.5% of the pixels) the level-0 weight is 1%, and the picture is 64 dB from mode 4. The worst picture is 39.0 dB, near the end of the move, where level 0 carries 91% of the weight and 24% of the pixels still wait for it.

So the statement "one cache of about 21 MB, whatever the number of materials" needs a condition: it holds for views like the ground plane. A surface that faces the camera between two mip levels can want about twice as many tiles at 1080p as the cache has. The sizes that would cover it were not built or measured here.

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
- **This is wall-clock time and it includes the CPU work**: the feedback draw, the readback, the tile manager. It is not split into GPU and CPU here.
- **The moving row is light work for the cache**: 1.15 to 1.23 tiles decoded and dropped per frame. The prototype's walk decodes 4.2 per frame and its run 14.5.
- **The spread is large.** Single rounds of the cache rows range from 0.20 to 0.72 ms, of the texture rows from 0.10 to 0.50 ms. u0027 is higher than the other two in most rows. The machine was in normal use.
- **The per-pixel mode** takes 168 to 361 ms per frame for the same texels.
- Decode at load in these runs: 62 to 83 ms (fifteen repeats); the decode inside the load was 115.5, 80.8 and 83.0 ms.

### What I found on the way, mode 6

- **The cache size of the prototype does not cover every view.** See the section above. This is the main finding.
- **A missing tile can fall back a long way.** On the pan path the camera is close and only level 0 is wanted, so levels 1 to 4 are not in the cache. A tile that comes into view shows the 64 x 64 level until it is decoded one frame later. That is the 38.8 dB frame (0.9% of the pixels). The prototype has the same rule. Asking for one coarser level as well would soften it; not built.
- **No integer render target either.** The feedback picture packs each wanted tile into two bytes of an ordinary RGBA8 target (`level << 10 | tile y << 5 | tile x`), because integer textures were already refused for sampling on this GPU (u0020). RGBA8 stores the bytes exactly: linear target, no blending, no multisampling.
- **The page table is a buffer, like the latents.** One `uint` per tile, 2,208 entries, read in the pixel shader.
- **No staging texture.** The prototype decodes into a small staging texture and copies, because drawing into the large cache texture cost time in proportion to its size. A compute shader writes single texels of the cache texture directly, so the copy is not needed here.
- **The feedback pass asks for the level on the other side too.** Its derivatives are taken at 1/8 resolution and the picture's at full resolution, so close to a whole mip level the two can disagree. Every second feedback pixel then asks for the pair of levels on the other side. On this wall, which faces the camera, the two agree anyway.
- **The picture pass must work out the mip level itself**, with the same formula as the per-pixel mode. Check 6 shows it lands within one 8-bit step of the hardware's own trilinear filtering.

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

## Code map

| File | What it does |
|---|---|
| `scripts/unity_export.py` | Copies the codec file, the ASTC baseline and the reference mip chain into the Unity project; writes the PyTorch decode and the hashes for the checks |
| `Assets/Scripts/CodecFile.cs` | Loader: header, grid layout, latents into one `uint` per cell, FP16 weights into floats |
| `Assets/Shaders/CodecDecode.hlsl` | The decoder for one texel: 4 grid cells, position values, one-hot mip level, MLP 56 > 64 > 64 > 8 |
| `Assets/Shaders/CodecDecode.compute` | Decode at load: runs the decoder for every texel of one mip level |
| `Assets/Scripts/CodecDecoder.cs` | Uploads latents and weights, dispatches once per mip level, times the decode |
| `Assets/Scripts/AstcFile.cs` | Loads astcenc `.astc` files as GPU textures |
| `Assets/Scripts/MaterialSets.cs`, `MaterialSet.cs` | Build the six modes and their sizes |
| `Assets/Shaders/Wall.shader` | The wall's material: three texture reads (or the decoder, for mode 5; or the page table and the cache texture, for mode 6), then simple lighting |
| `Assets/Scripts/Demo.cs` | The scene: mode switch, labels, camera, the camera path, the timing run |
| `Assets/Scripts/TexelCache.cs` | Mode 6: the cache texture, the page table, the tile manager, the feedback draw and its readback |
| `Assets/Shaders/TexelCache.compute` | Mode 6: decodes the new tiles of a frame into the cache texture |
| `Assets/Shaders/CacheFeedback.shader` | Mode 6: the feedback pass |
| `Assets/Shaders/TexelCacheCommon.hlsl` | Mode 6: tiles, page table rows and the mip level, shared by the picture pass and the feedback pass |
| `Assets/Scripts/RunLog.cs` | Appends each measurement to `results/unity_runs.jsonl` |
| `Assets/Editor/*.cs` | Menu "Demo": project settings, scene builder, env check, loader check, quality check, cache check, pictures, player build |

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

## Not done

- Play mode inside the editor was not run by hand; the built player and the batch-mode checks were.
- No phone, no Android or iOS build (this Unity install has the macOS build module only), one material.
- Mode 6 with many materials. The memory gain of the texel cache needs many materials in one scene; with one, mode 6 uses more memory than ASTC.
- A cache size that covers a surface facing the camera between two mip levels, and its cost.
- Mode 6 in the timing run is wall-clock only: GPU time and CPU time are not separated.
- Anisotropic filtering, a second decoder size, and a tilted view like the prototype's ground plane.
