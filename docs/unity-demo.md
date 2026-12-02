# Unity demo: codec A in a real engine

Built Sun 15 Nov 2026. Unity 6000.3.14f1, Metal, Apple M5 Pro. Every measured number below names its run in `results/unity_runs.jsonl` (ids `u....`) or `results/runs.jsonl` (ids `r....`). Sizes that are computed say how. 1 MB = 10^6 bytes.

## What this is, and what it is not

- **It is** proof that codec A runs in a real engine: Unity loads the headline file (r1049), an HLSL compute shader (计算着色器) decodes it, and the result matches the PyTorch decode within GPU rounding.
- **It is not** a new research result. The quality and memory numbers stay the Python ones. The per-frame numbers to quote stay the Metal ones.
- **The honest limit:** decode at load (加载时解码) leaves a full uncompressed texture on the GPU. It saves download and file size, not runtime memory. The runtime memory saving comes from the texel cache (纹素缓存), which exists only as the Metal prototype (`shader/cache_demo.swift`). The scene says this on screen.

## How to run it

- **Editor:** Unity Hub > Add project from disk > `unity/`. Open `Assets/Scenes/Demo.unity`, press Play.
- **Built app:** `unity/Build/NeuralTextureDemo.app` (not in git; rebuild with the menu Demo > Build Player).
- **Keys:** 1 to 5 mode, V view (lit, colour, normal, roughness, AO), F vsync on or off, arrows or WASD move, Q and E zoom.
- **First:** `.venv/bin/python scripts/unity_export.py` must have run once on this machine. It copies the files the scene loads and writes the references for the checks.

Screenshots of every mode with the labels: `results/figures/unity/screen/mode_1.png` to `mode_5.png`.

## The five modes

| Key | Mode | File, full mip chain | Level-0 PSNR | GPU memory this mode needs |
|---|---|---|---|---|
| 1 | Original (uncompressed) | 85.33 bpp, 44.74 MB | reference | 67.11 MB (3 x RGBA8) |
| 2 | ASTC, same size (10x10, 10x10, 12x12) | 4.63 bpp, 2.43 MB | 28.78 dB | 2.43 MB |
| 3 | ASTC, same quality (8x8, 5x5, 12x12) | 10.71 bpp, 5.61 MB | 33.96 dB | 5.61 MB |
| 4 | Codec A, decoded once at load | 4.57 bpp, 2.39 MB | 33.94 dB | 67.11 MB (3 x RGBA8) |
| 5 | Codec A, decoded per pixel every frame | 4.57 bpp, 2.39 MB | as mode 4 | 4.51 MB (latents + weights) |

- Sizes: u0007 (export) and u0022. PSNR: measured in Unity by reading the textures back from the GPU, u0022.
- ASTC is astcenc `-exhaustive` (the P13 files), the same baseline the headline quotes. Block sizes are for colour, normal, packed.
- GPU sizes are computed from the texture formats, not read from a profiler.
- Mode 5's 4.51 MB is computed: (1,118,481 cells + 8,328 weights) x 4 bytes. It is larger than the 2.39 MB file because each grid cell sits in one `uint`; grid 0 needs only 16 of those 32 bits.
- The column is what each mode needs by itself. The demo keeps all five loaded so that switching is instant, about 147 MB in total.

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

All five checks were re-run after the last code change.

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

## Code map

| File | What it does |
|---|---|
| `scripts/unity_export.py` | Copies the codec file, the ASTC baseline and the reference mip chain into the Unity project; writes the PyTorch decode and the hashes for the checks |
| `Assets/Scripts/CodecFile.cs` | Loader: header, grid layout, latents into one `uint` per cell, FP16 weights into floats |
| `Assets/Shaders/CodecDecode.hlsl` | The decoder for one texel: 4 grid cells, position values, one-hot mip level, MLP 56 > 64 > 64 > 8 |
| `Assets/Shaders/CodecDecode.compute` | Decode at load: runs the decoder for every texel of one mip level |
| `Assets/Scripts/CodecDecoder.cs` | Uploads latents and weights, dispatches once per mip level, times the decode |
| `Assets/Scripts/AstcFile.cs` | Loads astcenc `.astc` files as GPU textures |
| `Assets/Scripts/MaterialSets.cs`, `MaterialSet.cs` | Build the five modes and their sizes |
| `Assets/Shaders/Wall.shader` | The wall's material: three texture reads (or the decoder, for mode 5), then simple lighting |
| `Assets/Scripts/Demo.cs` | The scene: mode switch, labels, camera, the timing run |
| `Assets/Scripts/RunLog.cs` | Appends each measurement to `results/unity_runs.jsonl` |
| `Assets/Editor/*.cs` | Menu "Demo": project settings, scene builder, env check, loader check, quality check, pictures, player build |

## Re-running

```
.venv/bin/python scripts/unity_export.py
U=/Applications/Unity/Hub/Editor/6000.3.14f1/Unity.app/Contents/MacOS/Unity
$U -batchmode -projectPath unity -executeMethod LoaderCheck.Run -quit
$U -batchmode -projectPath unity -executeMethod QualityCheck.Run -quit
$U -batchmode -projectPath unity -executeMethod Shots.Run -quit
$U -batchmode -projectPath unity -executeMethod PlayerBuild.Run -quit
unity/Build/NeuralTextureDemo.app/Contents/MacOS/NeuralTextureDemo -timing -runlog "$PWD/results/unity_runs.jsonl"
```

The timing run takes about two minutes and opens a window. Close the Unity editor before the batch-mode commands; a project can be open in one editor only.

## Not done

- Play mode inside the editor was not run by hand; the built player and the batch-mode checks were.
- No phone, no Android build, one material.
- The texel cache is not ported.
