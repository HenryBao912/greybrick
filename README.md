# Greybrick: a small neural texture codec, measured against ASTC

I built a photoreal Unreal environment, Hutong After Rain, and its textures were many and large. That is why I started to look at texture compression. This repo is a small rebuild of NVIDIA's neural texture compression, done to find out what the idea costs and where it stops paying. I had no machine learning experience before it, so it is also a learning project. The brick wall from that scene is the first material here.

How it works: a PBR material (color, normal, roughness, AO) is stored as one grid of 2-bit numbers plus a tiny neural network that turns them back into all eight channels. The repo trains that codec in PyTorch, measures it against ASTC on memory, quality and decode cost and against NVIDIA's RTXNTC on quality per bit, and runs it in Metal shaders on a laptop and on an iPhone, and in a Unity scene. The numbers below include the ones that go against it.

Two things surprised me:

- My own test set flattered me. On the eight materials I developed on, the codec looked level with RTXNTC. On 30 materials it had never seen, it lost.
- Less data on disk is not less GPU memory. The files are half the size of ASTC, but in the Unity scene the texel cache takes the saving back with up to eight materials.

Next: beat RTXNTC. On the 30-material benchmark it is 0.8 dB ahead of this codec at the same memory, and the loss is on the easy materials. That is the current work.

The code, the tables and the figures call the main design "codec A". "Codec B" is a second design, kept as a negative result.

![128x128 crop of the hutong wall at about 4 bpp: original, ASTC, codec A with two decoder sizes, codec B](results/figures/crops_hutong_wall_2048.png)

## Result

Two sets of materials, all at 2048x2048 with a full mip chain and three seeds. The first set is the eight materials the codec was developed on. The second is a benchmark of 30 materials that were drawn at random before any of them was compressed, with the recipe frozen. Codec A is 4.57 bits per pixel for the whole chain. ASTC is astcenc 5.7.1 at `-exhaustive`. For each material it gets the best of five texture layouts and of every mix of the six square block sizes (540 mixes).

Against ASTC, codec A needs about half the memory for the same quality, and that holds on the benchmark. Against NVIDIA's RTXNTC, codec A loses on the benchmark by about 0.8 dB at the same memory.

| Against ASTC | eight development materials | 30 benchmark materials |
|---|---|---|
| ASTC memory for codec A's level-0 quality | 1.18x to 2.67x, median 2.23x, mean 2.10x | 0.90x to over 7.01x, median 2.04x, mean 2.16x |
| Level-0 quality at the same chain memory | +1.11 to +5.87 dB, median +4.20, mean +3.91 | -0.74 to +10.06 dB, median +3.20, mean +3.39 |
| Materials where codec A is above ASTC | 8 of 8 | 29 of 30 |
| Mip levels 0 to 5 above ASTC, all seeds | 144 of 144 | 536 of 540 |

![Bits per pixel that Greybrick, RTXNTC and ASTC need for the same level-0 quality, one row per development material](results/figures/headline.png)

The memory ratio uses the cheapest real ASTC mix that reaches codec A's quality, and that mix is then a little above it (0.03 to 1.05 dB on the eight). On a straight line between ASTC mixes, at exactly the same quality, the ratio on the eight is 1.13x to 2.63x, median 2.17x.

The layouts are: color, normal and a third texture for AO and roughness (in two channels, or as luminance and alpha), and three two-texture layouts that put AO or roughness in the alpha of the color or beside the normal's X and Y. With the first layout alone, the one an earlier version of this table used, the numbers on the eight are 2.30x and +4.74 dB. All layouts per material: [`results/figures/astc_layouts_table.md`](results/figures/astc_layouts_table.md).

Full table of the eight with run ids: [`results/figures/headline_table.md`](results/figures/headline_table.md). The long comparison, row by row, with the limits of each number: [`docs/astc-vs-ours.md`](docs/astc-vs-ours.md).

### The 30-material benchmark

The eight development materials are not a fair test, because the recipe was chosen with them in view. So I fixed a rule, drew 30 other materials with it, and committed the list before the first run: every ambientCG material that has the four maps and a 2K PNG download and is not one of the eight, shuffled with a fixed seed, the first 30 taken (`scripts/select_materials.py`, `textures/bench30/selection.json`). No material was looked at before the draw. One pick was replaced by the next reserve because its files are not square, and none was replaced because of a result. The codec A recipe is the headline recipe with no change. These runs were trained on an RTX 4080. The same recipe on that card gives the hutong wall within 0.02 dB of the laptop run at level 0.

![The same figure for the 30 benchmark materials](results/figures/bench30.png)

- ASTC is above codec A on one material, RoofingTiles011B (-0.74 dB at the same memory, 0.90x). WoodFloor024 is level with ASTC (+0.08 dB, 1.08x).
- The 7.01x of Fabric081A is a lower bound: no ASTC mix reaches codec A's quality on it, so the ratio uses the largest mix.
- RTXNTC is above ASTC on all 30.

Full table, per material and per category, with both ASTC baselines: [`results/figures/bench30_table.md`](results/figures/bench30_table.md). The PC, the versions and the times: [`results/bench30_environment.json`](results/bench30_environment.json).

### Against RTXNTC

I ran NVIDIA's RTXNTC SDK (v0.10.1 beta) on all 38 materials, on an RTX 4080, with the same mip chain as input and the same scoring. An RTXNTC file holds two sets of network weights, FP8 and INT8. I scored both from the same files, and INT8 is the better one (by 0.10 dB at the median on the eight and 0.15 dB on the 30), so the rows below use INT8. Codec A minus RTXNTC at codec A's memory, level 0:

| | eight development materials | 30 benchmark materials |
|---|---|---|
| Codec A better | 5 | 9 |
| RTXNTC better | 3 | 17 |
| Level (under 0.2 dB) | 0 | 4 |
| Codec A minus RTXNTC | -2.48 to +1.23 dB, median +0.32, mean -0.31 | -4.59 to +2.22 dB, median -0.83, mean -0.84 |
| RTXNTC memory for codec A's quality | 0.60x to 1.30x, median 1.08x | 0.40x to 1.57x, median 0.81x |

RTXNTC wins the benchmark. On the eight development materials the two looked level, and that was the view from materials the recipe had seen. With RTXNTC's FP8 weights the benchmark gives -0.69 dB at the median and 11 materials to 17.

Where codec A loses is not random. The easier a material is for ASTC, the more codec A loses to RTXNTC (rank correlation -0.71 over the 30). On the seven materials where ASTC is above 36 dB at this memory, RTXNTC is better on all seven, by 1.8 to 4.6 dB. On the other 23 the count is 9 for codec A, 10 for RTXNTC and 4 level. All six Tiles materials go to RTXNTC. This is a pattern in the rows, not a tested claim.

RTXNTC also compresses much faster: 13 to 57 s per material on the RTX 4080, against about five minutes for codec A on the same card or on an Apple M5 Pro.

The limits of this test: RTXNTC had one seed and its default training length. I ran six of its latent shapes, and none lands on 4.57 bpp, so its value there is a straight line between two measured runs. Tables: [`results/figures/rtxntc_table.md`](results/figures/rtxntc_table.md) for the eight, with RTXNTC against ASTC at every rate, and the benchmark table above for the 30.

### Where the gain is small

The gain depends on the material. On the benchmark it runs from below ASTC to more than 7x. Two of the eight development materials gain little: the wood floor (WoodFloor051, 1.18x) and the Bricks059 wall (1.43x). The score is the error over all eight channels together, and a single map can be below ASTC: at equal memory that is so on 4 of 32 maps (normal, roughness and AO of the wood floor, roughness of Bricks059). I predicted which materials would gain most from how much their maps repeat each other, and the prediction failed (rank correlation 0.38).

## What it costs

The 2.2x above is the size of the compressed data. It becomes a saving of GPU memory at run time only if the renderer never holds the decoded textures, and in the engine test further down it does not become one with up to eight materials.

ASTC is decoded and filtered by the GPU hardware. Codec A runs a network for every texel it reads. Measured on an Apple M5 Pro laptop GPU:

| | codec A, 64,64 decoder | 32,32 | 16,16 | ASTC |
|---|---|---|---|---|
| One decode per pixel, 2048x2048 | 10.4 ms | 4.2 ms | 1.4 ms | 0.074 ms |
| Trilinear filtering, 1080p (8 decodes per pixel) | 54.5 ms | 18.6 ms | 7.4 ms | about 0.2 ms |

One decode per pixel is 140, 56 and 19 times the cost of ASTC for the three decoders. The ASTC value needs care: the pass is so light that the GPU does not go to full clock for it. It reads 0.074 ms directly after a heavy pass and 0.35 ms after a pause (runs r1655 to r1734, five repeats). The first row of the table gives the full-clock value, because that is the state the decoders run in. The ASTC value in the second row is from an earlier run (r1175), before this control, and was not measured again. `docs/astc-vs-ours.md` quotes 0.12 to 0.15 ms and "10 to 87 times" from earlier runs, where ASTC was between the two states; that ratio is too low.

Compression is slow too. The headline runs take 272 to 335 s per material on the laptop, against 14 to 41 s for an ASTC chain at `-exhaustive`. Without mips it is 213 s, against about 5 s for ASTC `-thorough`.

So a renderer cannot sample this codec per pixel the way it samples ASTC. Three ways around that are in the repo.

**The texel cache (the one that needs no TAA).** Decode each texel once when it comes into view, into an ordinary texture, and let the hardware filter that. The Metal prototype (`shader/cache_demo.swift`) has a feedback pass, a budget of 32 tiles per frame, a fixed cache with eviction and a fallback level. At 1080p it takes 0.21 to 0.22 ms per frame with a still camera and 0.36 to 0.56 ms with a moving one, plus 0.13 to 0.19 ms of CPU, on a view where ASTC samples in 0.15 ms. The image is full trilinear filtering of the decoded chain to within 2 of 255; at most 0.6% of pixels are briefly on a coarser level. The price is a cache limited to 628 tiles, about 22 MB at 1080p, whatever the number of materials. That size was enough for the ground-plane views of the prototype. It is not a general bound: in the Unity demo, a wall that faces the camera between two mip levels wants up to 1,344 tiles, and the cache holds 628. The coarser level then stands in, and the picture stays at 39 dB or better against the full decode (u0026). Runtime memory is then the compressed files plus the cache. The first estimate, arithmetic on measured sizes, was 1.9x less than ASTC with 64 materials loaded and no gain under about 8. The Unity test with one to eight materials (below) is less kind: no saving up to eight, and the cache that holds the picture in every view tried there is four times larger than the prototype's. There is also no gain against an engine that already streams only the visible ASTC tiles. Measured again in both GPU clock states, the cache costs 1.5 times ASTC's sampling with a still camera. With a moving camera it costs 2.2 to 3.5 times with the 64,64 decoder and 1.7 to 2.5 times with the 32,32 one (r1655 to r1734, both sides at full clock). Table: [`results/figures/texel_cache_table.md`](results/figures/texel_cache_table.md).

**On a phone.** The same texel cache loop on an iPhone 17 Pro Max (A19 Pro), 1920x1080, hutong wall, two runs (r1735 to r1766):

| GPU time per frame | 64,64 decoder | 32,32 decoder | ASTC on the same view |
|---|---|---|---|
| Still camera | 0.91 to 0.93 ms | 0.88 to 0.93 ms | 0.52 to 0.55 ms |
| Moving camera: walk, run, turn | 1.25, 2.1, 1.5 ms | 1.0, 1.3, 1.1 ms | 0.52 to 0.55 ms |

That is 1.7 times ASTC's sampling cost with a still camera. With a moving camera it is 2.3 to 4.0 times with the 64,64 decoder and 1.9 to 2.6 times with the 32,32 one. The CPU adds 0.9 to 1.2 ms per frame for the tile bookkeeping, which is as much as the GPU time and is not in these ratios. The image equals the Python view to the same level as on the laptop (largest difference 2 of 255). Decoding per pixel is out of reach on the phone: one decode per pixel at 2048x2048 takes 41, 18 and 6 ms for the three decoders, about 110, 50 and 16 times ASTC. Both sides of every ratio here were timed directly after a heavy pass, so that the GPU is at the clock of a busy frame; timed alone, ASTC on the phone reads 1.1 to 1.3 ms. The phone's ASTC value is less steady than the laptop's (0.28 to 0.57 ms at 2048x2048), so read the ratios as approximate. The thermal state was "nominal" in the first run and reached "fair" in the second, with the same times. App and method: [`phone/README.md`](phone/README.md).

**Stochastic filtering.** One decode per pixel with a random texel choice. After 8 averaged frames with a still camera it is above ASTC (`-thorough`, equal memory) on all eight materials. One frame alone is 3 to 9 dB below ASTC, so it needs temporal anti-aliasing. Table: `results/figures/stochastic_table.md`.

**Decode once at load.** This is mode 4 of the Unity demo. It saves download and file size. It saves no runtime memory, because the GPU then holds a full uncompressed texture.

## The Unity demo

`unity/` is a Unity 6 project (6000.3.14f1, built-in pipeline). It loads the headline file of the hutong wall, decodes all 12 mip levels with an HLSL compute shader in 59 to 83 ms, and shows seven modes, switched with keys 1 to 7: original, ASTC at the same size, ASTC at the same quality, codec A decoded at load, codec A decoded per pixel, codec A through the texel cache, and the same with the cache stored as ASTC.

![Unity demo, mode 6: codec A through the texel cache](results/figures/unity/screen/mode_6.png)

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

The memory sizes are computed from the formats; Metal's own counter agrees to about 14 MB. One MB is 10^6 bytes in this document. The reason for all of this is that a decoded tile in the cache is uncompressed, 8 bytes per texel, about eight times ASTC at the same quality. The cache pays only when a small part of the loaded texels is in view. Write-up with every check and timing: [`docs/unity-demo.md`](docs/unity-demo.md).

**On an iPhone.** The same scene, built for iOS, on an iPhone 17 Pro Max at the screen's own size (2868x1320, 120 Hz), one round (ui0001 to ui0003). It holds 120 Hz in every row, with ASTC textures and with the texel cache: no late frame in 30 rows of 600 frames. Drawn back to back, ASTC takes 0.35 to 0.90 ms of GPU time per frame. The texel cache takes 1.2 to 4.4 ms with a still camera (3.1 to 7.8 times ASTC) and 1.9 to 9.8 ms when the camera moves along the walls (3.4 to 10.9 times). With 4 or 8 materials and a moving camera the large cache still drops about 9 tiles per frame, so parts of the picture show a coarser level for a moment. Table: [`results/figures/unity_phone_table.md`](results/figures/unity_phone_table.md).

## How the codec works

- One latent grid at half the texture's resolution, 8 channels, 2 bits per value.
- To decode a texel, a 64,64 MLP (8,328 weights, stored as 16-bit floats) reads the 4 nearest latent vectors, a position code and the mip level, and returns all 8 channels at once.
- Compression is training: the grid and the MLP are fitted to one material. The file is the grid plus the weights.
- One grid serves two mip levels, and the smaller grids use 4 bits. The whole chain adds 13% to level 0. An ASTC chain adds 33%.
- One file can carry a second, cheaper decoder for the same latents (0.1% to 0.3% more file).

Part of the gain is that ASTC compresses each texture alone, while one set of latents stores what the maps share.

## What is not here

- One phone, a high-end one, in two runs of about two minutes at 1080p off screen. No Android device, no mid-range phone, no long session, no power draw. Every other runtime number is from one laptop GPU.
- The texel cache in Unity is measured with up to eight materials. More than eight, a better encoder for the compressed cache, a rule against pop-in and anisotropic filtering are not done. The Unity scene ran on one iPhone, in one round of about six minutes.
- Quality is PSNR and normal angle, with an SSIM check at one rate. No perceptual metric.
- ASTC has the six square block sizes only (not the eight non-square ones), and the same block size on every mip level. RTXNTC has one seed and its default settings.
- The eight development materials are not a held-out test. The grid and the decoder were tuned on the hutong wall. The later choices (the mip chain, the second decoder, decay 2 against decay 4) were compared on all eight before the headline recipe was fixed: about 12 training runs on each ambientCG material and more on the stand-in bricks. The 30 benchmark materials are held out, but they are from one source (ambientCG), at one resolution, with one set of four maps.
- Nothing here explains why codec A loses to RTXNTC on the easy materials, and no change to the codec was tried after the benchmark.
- Codec B (latents stored as ASTC so the hardware can filter them) only ties ASTC. It is kept as a negative result, with two other side results, at the end of `docs/astc-vs-ours.md`.

## Run it

Measured with Python 3.15, PyTorch 2.15 and astcenc 5.7.1 on macOS (Apple silicon). Training uses MPS when it is there, then CUDA, then the CPU. The shader programs need macOS and Metal.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/fetch_assets.py        # astcenc (2 MB) and six CC0 materials (about 360 MB download)

for t in tests/test_*.py; do .venv/bin/python $t; done
```

Compress one material with a full mip chain, then decode it from the files and score it:

```
.venv/bin/python compress.py --material textures/standin_bricks/material.json --target-bpp 4.57 --mips
.venv/bin/python evaluate.py
```

For a first try in a few seconds, add `--size 512 --steps 3000`.

The headline runs are `.venv/bin/python experiments/p12_6_chain_decay.py 2 hutong2k` and the same for the other seven keys in that script (run it from the repo root; seeds through the `SEED` variable), and `scripts/headline_report.py` builds the table from the run records. The ASTC side is `experiments/p18_astc_layouts.py` (about 50 minutes of CPU for the eight materials) and `scripts/astc_layouts_report.py`. `scripts/plot_headline.py` draws the figures of the Result section from the tables (`--bench30` for the benchmark).

The benchmark: `scripts/select_materials.py` wrote the selection file (do not run it again, the ambientCG list changes), `scripts/fetch_assets.py bench30` downloads the 30 materials (about 2 GB), `experiments/p17_bench30.py` runs the three methods (about 10 hours on an RTX 4080; the RTXNTC part needs the SDK's `ntc-cli` on an NVIDIA GPU), `experiments/p18_astc_layouts.py` with the 30 folder names makes the other ASTC layouts (about 3 hours of CPU), and `scripts/bench30_report.py` builds the table.

Every run appends one line to a record file: `results/runs.jsonl` (codec A and the first ASTC layout), `results/astc_layout_runs.jsonl` (the five ASTC layouts), `results/rtxntc_runs.jsonl` and `results/rtxntc_int8_runs.jsonl` (RTXNTC; the second file has the FP8 and the INT8 score of each file), `results/unity_runs.jsonl` (Unity). These files hold the runs behind every number here, and the tables name them by id.

For the Unity demo, run `.venv/bin/python scripts/unity_export.py` once (it writes the uncompressed reference chain, which is not in the repo), then open `unity/` in Unity and press Play in `Assets/Scenes/Demo.unity`. The iPhone build, install, start and record transfer are in `scripts/unity_phone.py` (see its docstring); it needs Xcode, Unity's iOS module and a paired phone.

## Layout

| Path | What |
|---|---|
| `ntc/` | The codec: model, training, mip chain, file format, ASTC wrapper, metrics |
| `compress.py`, `evaluate.py` | Command line: train and write a file; decode a file and score it |
| `experiments/` | One script per experiment (`p0` to `p18`, with gaps) |
| `scripts/` | Reports, figures, plane renders, the cache simulation, shader drivers, the RTXNTC comparison |
| `phone/` | The Metal measurements as an iPhone app |
| `shader/` | Metal programs: decode timing, the mip chain with filtering, the texel cache prototype |
| `unity/` | The engine demo |
| `results/` | Run records, tables and figures |
| `tests/` | Checks on the metrics, the file format, the mip chain and the cache rules |

## Other projects

Read on 2 Dec 2026, from each project's own pages. The table gives what each one reports and does not rank them. I ran only RTXNTC myself; that result is in the section "Against RTXNTC" above.

| Project | What it is | Baseline it reports | Filtering at runtime |
|---|---|---|---|
| [NVIDIA RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC) | The production SDK, with a CUDA compressor | BCn: 2.5 MB against 12 MB for a 2K material | Stochastic filtering with a denoiser or DLSS; a feedback mode that decodes visible tiles to BCn (DX12) |
| [Intel TSNC sample](https://github.com/GameTechDev/TextureSetNeuralCompressionSample) | Latents stored as BC1 textures, small MLP | Uncompressed and BC, with FLIP | The hardware filters the latents |
| [richgel999/nntc](https://github.com/richgel999/nntc) | No network: two texture samples and one small matrix per pixel | Not stated | Full hardware filtering |
| [adprogit/mini_neural_texture_compr](https://github.com/adprogit/mini_neural_texture_compr) | PyTorch and WebGPU rebuild of the NVIDIA paper | Downsampling at equal rate, one material | Bilinear, mip 0 only |
| [bhouston/three-ntc](https://github.com/bhouston/three-ntc) | three.js loader and in-browser trainer | No quality numbers | Not described |
| [mmathew23/neural-compression-textures](https://github.com/mmathew23/neural-compression-textures) | PyTorch rebuild of the NVIDIA paper | No numbers | Python only |

What this repo adds to that list:

- ASTC as the baseline, with a strong encode: `-exhaustive`, five texture layouts, every mix of the six square block sizes, a full mip chain. Three seeds of codec A. None of the pages above compares with ASTC.
- Decode on feedback with an uncompressed cache (the texel cache), built in Metal on a laptop and a phone and in Unity, with its costs measured. It needs no TAA and no denoiser.
- A run record for every number, tables per material, and the results that went against the codec.

What the others have and this repo does not: fast compression (RTXNTC took 13 to 20 s per material on an RTX 4080 for the eight development materials; this takes about five minutes on the same card or on an Apple M5 Pro), BCn output, latents the hardware can filter (Intel, nntc), and a maintained SDK.

## Prior work

- Vaidyanathan et al., "Random-Access Neural Compression of Material Textures", SIGGRAPH 2023, and NVIDIA's RTXNTC SDK. The latent grids, the small MLP, one grid for two mip levels and stochastic filtering come from there. The SDK also describes inference on sample, on load and on feedback; the texel cache here is related to the third.
- Belcour, "Neural Texture Compression using Hypernetworks", arXiv 2606.26913, 2026. Several decoder sizes on the same latents is that paper's idea. This repo measures it.
- Shi et al., "Neural Block Compression: Variable Bitrates Feature Blocks for Texture Representation", AAAI 2025.

## License

The code and documents are under the MIT license (`LICENSE`). The textures and tools have their own terms; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
