# Greybrick: a small neural texture codec, measured against ASTC

**At the median, the same PSNR as ASTC in less than half the memory, and above NVIDIA's RTXNTC on quality per bit.** On the same NVIDIA GPU, RTXNTC decodes [13 times faster](#what-it-costs). A research prototype by one person. It is not a shipping SDK.

[![The interactive overview: an exploded drawing of one compressed material and a live comparison with ASTC](docs/figures/overview.png)](https://henrybao912.github.io/greybrick/)

**[Interactive overview](https://henrybao912.github.io/greybrick/)** · [Limits](#the-limits-in-short) · [Results](#results) · [Decode cost](#what-it-costs) · [Unity](#the-unity-demo) · [How I got here](docs/history.md) · [Reproduce](docs/reproduce.md) · [Releases](https://github.com/HenryBao912/greybrick/releases)

I built a photoreal Unreal environment, Hutong After Rain, and its textures were many and large. That is why I started to look at texture compression. This repo is a small rebuild of NVIDIA's neural texture compression, done to find out what the idea costs and where it stops paying. I had no machine learning experience before it, so it is also a learning project.

A PBR material (color, normal, roughness, AO) is stored as small grids of low-bit numbers plus a tiny neural network that turns them back into all eight channels. The repo trains that codec in PyTorch, measures it against ASTC, RTXNTC, Basis Universal and AVIF, and runs it in Metal shaders on a laptop and an iPhone, and in Unity.

This page is about the current recipe, **v3c**. The recipes before it, with every test and table, are in [`docs/history.md`](docs/history.md). The code and the tables call the main design "codec A".

## v3c in one table

A file is 4.67 bits per pixel for the whole mip chain at 2048x2048.

| | Result | Tested on |
|---|---|---|
| ASTC memory for the same level-0 PSNR | 2.65 times v3c, median | 30 new materials, three seeds |
| ASTC memory for a mean FLIP error that is not higher | 1.62 times v3c, median (0.51 to 3.19) | eight development materials, one seed |
| Level-0 PSNR against RTXNTC at the same memory | +1.25 dB, median (-1.26 to +2.71), above on 28 of 30 | 30 new materials, three seeds |
| Basis Universal download, same PSNR / same FLIP rule | 2.09 / 1.29 times v3c, median | eight development materials, one seed |
| AVIF download, same level-0 PSNR | 0.77 times v3c, median: AVIF is smaller | eight development materials, one seed |
| Decode time against RTXNTC on an RTX 4090 | 12.9 times slower | one material |

"New" means that no method had compressed the material before the test, and that the recipe and the rule for a win were committed before the first run.

## The limits, in short

- **A renderer cannot sample it per pixel.** On an Apple M5 Pro, one decode per pixel with the first recipe costs 140 times an ASTC sample, and v3c is not cheaper. It needs a cache of decoded texels.
- **That cache takes the saving back.** In the Unity scene there is no memory saving with up to eight materials. For more materials I calculated it. With the cache stored as ASTC, v3c needs less memory than ASTC from 31 materials on, but a view of 32 materials can need a larger cache than that allows. So I do not claim that v3c saves GPU memory ([the three steps](#gpu-memory-with-the-texel-cache)).
- **The gain is smaller for the eye than by PSNR.** Compare the first two rows of the table.
- **For the download alone, AVIF is smaller.** A GPU cannot sample an AVIF file, so it must be unpacked first.
- **The lead over RTXNTC is at level 0.** At the small mip levels it holds only [for the levels that each file decodes itself](#the-small-mip-levels-have-a-cheaper-rival).
- **It compresses slowly.** One material takes about 33 minutes on the M5 Pro and a few minutes on an RTX 4080. RTXNTC takes under a minute.
- **The materials are narrow.** The clean tests use one source (ambientCG), one resolution and one set of four maps.

The full list is under [What is not here](#what-is-not-here).

## Results

### Against RTXNTC

I drew 30 materials with a fixed rule and a seed (`scripts/select_holdout3.py`). ASTC and RTXNTC ran on them first, and nobody read those records. Then I froze the recipe, wrote the win rule and the report, and committed all of it before the first run. The rule: a win if the median and the mean of v3c minus RTXNTC (INT8) at level 0 are both above +0.2 dB and more materials are above than below. The report ran one time.

| 30 new materials, three seeds | v3c | v3sc, a cheaper decoder |
|---|---|---|
| Level 0 minus RTXNTC at the same memory | -1.26 to +2.71 dB, median +1.25, mean +1.13 | -1.80 to +2.70 dB, median +1.11, mean +0.93 |
| Codec A better / RTXNTC better / level | 28 / 2 / 0 | 26 / 3 / 1 |
| Over ASTC at the same memory, median | +4.78 dB | +4.58 dB |
| ASTC memory for the same PSNR, median | 2.65x | 2.59x |
| Chain bits per pixel | 4.672 | 4.660 |
| Multiplies per texel, levels 0 and 1 / smaller levels | 7,424 / 7,424 | 4,416 / 7,424 |

By the rule, both win. RTXNTC is better on two of the 30: Wicker011B (-1.26 dB) and TactilePaving004 (-0.21). At level 0 the seeds of v3c differ by 0.00 to 0.28 dB (median 0.04). RTXNTC had one seed and its default training, and its value at this memory is a straight line between two measured runs. Table per material: [`results/figures/holdout3_table.md`](results/figures/holdout3_table.md). The rules: `experiments/p31_v3c.py`.

### The small mip levels have a cheaper rival

At mip level 4, v3c is above RTXNTC on all 30 materials, by 7.03 dB at the median. That compares the levels that each file decodes itself. A device can also make them from the decoded level 0 with a box filter. I tried this on the eight development materials, for v3c and for RTXNTC (INT8 weights), with one seed each. RTXNTC ran at 4.03 and 5.37 bits per pixel for the chain, and v3c is at 4.67.

For v3c, made levels 1 to 3 are better than its own on all eight, but at levels 4 and 5 two materials (WoodFloor051 and Fabric061) lose 2.2 to 4.3 dB. For RTXNTC, made levels 1 to 5 are better than its own on all eight. Against RTXNTC levels made this way, v3c's own levels 2 to 5 are 1.0 to 6.3 dB behind at the median. So my lead over RTXNTC at the small levels holds only for the levels that each file decodes itself. The lead at level 0 does not change.

Tables: [`results/figures/made_mips_table.md`](results/figures/made_mips_table.md) for v3c and [`results/figures/rtxntc_made_mips_table.txt`](results/figures/rtxntc_made_mips_table.txt) for RTXNTC. The rules were written before the runs: `experiments/p43_mips.py` and `scripts/rtxntc_mips.py`.

### Against ASTC

ASTC is astcenc 5.7.1 at `-exhaustive`. For each material it gets the best of five texture layouts and of every mix of the six square block sizes (540 mixes).

- **By PSNR,** ASTC needs 2.65 times the memory of a v3c file at the median of the 30 new materials, and 2.61 times on the eight development materials.
- **By the lit picture,** it needs 1.62 times on the same eight. I rendered each material under five light cases and compared the pictures with FLIP, a perceptual measure. The rival is the smallest ASTC mix whose mean error is not higher. ASTC is smaller on one, Tiles101. At equal memory v3c has the lower error on seven. Only level 0 is scored, and whole chains are counted.

Table: [`results/figures/astc_flip_table.md`](results/figures/astc_flip_table.md) (`experiments/p44_astc_flip.py`). The long comparison for the first recipe: [`docs/astc-vs-ours.md`](docs/astc-vs-ours.md).

### GPU memory with the texel cache

The sizes above are for the file alone. A game also needs the texel cache. I asked from how many materials v3c plus its cache needs less memory than ASTC, for a mean FLIP error that is not higher. My line was 32 materials. I wrote the rule of each step before its first score, and I found no saving that a game can count on.

| Step | Result | By its rule |
|---|---|---|
| 1. The plain cache, 2,512 tiles | v3c needs less memory from 58 materials on | stop |
| 2. The same cache stored as ASTC, 2.5 times smaller | from 31 materials on; at 32 the saving is 2% | go on, but it is close |
| 3. The cache that a 1080p view needs with 32 materials. Step 2 allows 2,656 tiles | walls that fill the screen 2,743, a closed room 1,450, a floor with boxes 673 | stop |

- **Step 1.** By PSNR the number is 25. With 1,256 tiles it is 29 by FLIP, but then 58% of the pixels are on a coarser level in a view of eight walls.
- **Step 2.** The second compression costs v3c 0.77 to 4.32 dB, so ASTC has a lower quality to match. The number is not solid: without any one of the eight development materials it is 24 to 46.
- **Step 3.** The need is the 95th percentile of 1,000 random views. The walls fail by 3%, and only close to a whole mip level, where my shader asks for extra tiles. At 2560x1440 they need 4,774.
- **All of this is computed, not measured.** With eight materials Unity measured more memory for the large plain cache than the formats give (129.3 against 109.9 MB). The tile counts of step 3 are from a simulation that gives all 12 counts that Unity measured.
- **ASTC had no cache of its own here.** Both sides keep whole files in GPU memory. ASTC can also keep its files on the disk and load tiles. I did not test that. One of its tiles takes about 2.8 KB at the mean, and a tile of the v3c cache takes 13.9 KB, so I expect ASTC to need less memory there.

Tables: [`cache_flip_table.md`](results/figures/cache_flip_table.md) (`experiments/p45_cache_flip.py`) and [`tile_need_table.md`](results/figures/tile_need_table.md) (`experiments/p46_tile_need.py`).

### As a download

- **Basis Universal** stores ASTC blocks with entropy coding. For the same PSNR it needs 2.09 times the size of a v3c file at the median of the eight development materials, and for a mean FLIP error that is not higher 1.29 times (0.26 to 2.51). By FLIP it is smaller on two of the eight ([`results/figures/flip_table.md`](results/figures/flip_table.md)). On 30 new materials it needs 2.20 times the size of a v3 file by PSNR ([`results/figures/basis_table.md`](results/figures/basis_table.md)).
- **AVIF** needs 0.77 times the bytes of a v3c file for the same level-0 PSNR (0.39 to 1.13), and v3c is smaller on only three of the eight. AVIF stores only level 0 here, because the device can make the mip levels ([`results/figures/avif_table.md`](results/figures/avif_table.md)).
- **Decode once, then store as ASTC on the device.** With 1.25 times the GPU memory of ASTC at the same quality, the download is only 1.19 times smaller than the best Basis or ASTC download, by PSNR. My line for a useful gain was 1.2 ([`results/figures/transcode_table.md`](results/figures/transcode_table.md)).

## What it costs

ASTC is decoded and filtered by the GPU hardware. Codec A runs a network for every texel it reads. Half precision, trained files, one material on each device, the mean of two run orders:

| | v3c, M5 Pro | v3sc, M5 Pro | v3c, iPhone 17 Pro Max | v3sc, iPhone 17 Pro Max |
|---|---|---|---|---|
| Every texel of level 0 at 2048x2048 | 11.27 ms | 6.81 ms | 51.9 ms | 31.1 ms |
| 1080p, every pixel between levels 0 and 1 | 50.8 ms | 31.5 ms | 244.7 ms | 150.2 ms |
| 1080p, every pixel between levels 1 and 2 | 51.1 ms | 46.1 ms | 249.6 ms | 205.5 ms |

On the M5 Pro, ASTC takes 0.074 ms for one decode per pixel at 2048x2048, and about 0.2 ms for trilinear filtering at 1080p.

**Against RTXNTC on the same GPU.** On an RTX 4090, with both codecs as Vulkan compute shaders and the same work, v3c takes 3.76 ms and RTXNTC takes 0.29 ms for every texel of a 2048 chain. The two decoders have the same size, so the difference is how the multiplies run: RTXNTC stores 8-bit weights and uses the GPU's matrix hardware, and v3c runs float dot products in a plain shader.

**A faster decoder is possible, and it is not ready.** With 8-bit integers through cooperative vectors the same chain takes 0.58 ms, which is 2.0 times slower than RTXNTC. Trained for that arithmetic, the eight development materials lose 0.37 dB at level 0 at the median. But Tiles101 loses 1.67 dB, and my limit for one material was 1.25 dB. I did not change it and run it again. All steps are in [`docs/history.md`](docs/history.md#what-it-costs).

So a renderer cannot sample this codec per pixel the way it samples ASTC. The repo has three ways around that, measured with the first recipe:

- **A texel cache.** Decode each texel once when it comes into view, into an ordinary texture, and let the hardware filter that. At 1080p on the laptop it costs 1.5 times ASTC's sampling with a still camera and 2.2 to 3.5 times with a moving one. On an iPhone 17 Pro Max it costs 1.7 times and 2.3 to 4.0 times, plus about 1 ms of CPU per frame. The price is the cache itself: 22 MB or more of uncompressed texels.
- **Stochastic filtering.** One decode per pixel with a random texel choice. It is above ASTC after 8 averaged frames and 3 to 9 dB below it in one frame, so it needs temporal anti-aliasing.
- **Decode once at load.** It saves download and file size, and no runtime memory.

Every number, the GPU clock control behind the ASTC value, and the phone table: [`docs/decode-cost.md`](docs/decode-cost.md).

## The Unity demo

`unity/` is a Unity 6 project. It decodes a brick wall with an HLSL compute shader and shows seven modes, switched with keys 1 to 7. Among them are ASTC at the same size, ASTC at the same quality, codec A decoded per pixel, and codec A through the texel cache.

![Unity demo, mode 6: codec A through the texel cache](results/figures/unity/screen/mode_6.png)

A second scene puts 1, 2, 4 and 8 materials on screen with one shared cache. The results go against the codec. This table is the first recipe on the laptop:

| | ASTC | Codec A, texel cache |
|---|---|---|
| GPU memory, 8 materials, cache of 628 tiles | 42.1 MB | 43.4 MB |
| The same, cache of 2,512 tiles | 42.1 MB | 109.6 MB |
| Frame time, still camera | 0.11 to 0.23 ms | 0.3 to 0.65 ms |
| Frame time, walking past new materials | 0.11 to 0.23 ms | 0.9 to 1.5 ms |

- **No memory saving up to eight materials.** A decoded tile in the cache is uncompressed, about eight times ASTC at the same quality.
- **New materials pop in**, and there is no anisotropic filtering.
- **On an iPhone 17 Pro Max** the scene holds 120 Hz with ASTC textures and with the cache. In GPU time the cache costs 3.1 to 7.8 times ASTC with a still camera and 3.4 to 10.9 times with a moving one.
- **v3c runs in the wall scene.** It matches PyTorch: 696 of 44,739,240 values differ, each by 1 of 255. The scene with eight materials has no v3c files yet. With v2 files the small cache (43.6 MB) is below ASTC of the same quality (53.8 MB), and the large cache is still twice ASTC.

More numbers and limits: [`docs/engine-summary.md`](docs/engine-summary.md). Every check and timing: [`docs/unity-demo.md`](docs/unity-demo.md).

## How I got here

| Recipe | What changed | New materials | Level 0 against RTXNTC at the same memory |
|---|---|---|---|
| First recipe | One grid, one decoder for all mip levels | 30, the benchmark | -0.83 dB, median; better on 9, worse on 17, level on 4 |
| v2 | Two grids, a second decoder for the small levels, more training for level 0 | 14 | +1.28 dB, median; better on 13, level on 1 |
| v3 | A finer grid from mip level 4 on, a larger decoder for the small levels | 30 | +1.20 dB, median; better on 25, worse on 4, level on 1 |
| **v3c** | v3 with the decoder size of v2 at every level | 30 | +1.25 dB, median; better on 28, worse on 2 |

Two things surprised me:

- My own test set flattered me. On the eight materials I developed on, the first recipe looked level with RTXNTC. On 30 materials it had never seen, it lost.
- Less data on disk is not less GPU memory. The files are half the size of ASTC, but in the Unity scene the texel cache takes the saving back with up to eight materials.

A second person ran the frozen v2 from a fresh clone on another GPU. Five materials gave the published level-0 values within 0.04 dB ([`docs/friend-run.md`](docs/friend-run.md)).

Some things did not work: another weight on the normal and the roughness in training, latents stored as ASTC ("codec B"), and two changes to the 8-bit training. They are written down too. Everything, in the order of the work: [`docs/history.md`](docs/history.md).

## How the codec works

- Each pair of mip levels has two latent grids. The first has 6 channels at half the resolution with 2 bits per value. The second has 4 channels at a quarter of the resolution with 4 bits. The small grids at the end of the chain use more bits.
- From mip level 4 on, the first grid has twice the resolution. That is the change that lifted the small levels.
- To decode a texel, a 64,48,32 MLP reads the 4 nearest vectors of the first grid, a bilinear blend of the second, a position code and the mip level. It returns all 8 channels at once. Mip levels 2 and smaller have their own decoder of the same size.
- Compression is training: the grids and the MLPs are fitted to one material. The file is the grids plus the weights, stored as 16-bit floats.

Part of the gain is that ASTC compresses each texture alone, while one set of latents stores what the maps share.

## What is not here

- One phone, a high-end one, in short runs of two to six minutes at 1080p off screen. No Android device, no mid-range phone, no long session, no power draw. Every other runtime number is from one laptop GPU, except the comparison with RTXNTC on an RTX 4090.
- The texel cache in Unity is measured with up to eight materials. The numbers for more are computed. A scene with more than eight, a better encoder for the compressed cache, a rule against pop-in and anisotropic filtering are not done. The Unity scene ran on one iPhone, in one round of about six minutes.
- Quality is PSNR and normal angle, with an SSIM check at one rate. The only perceptual tests are FLIP against Basis, ASTC and AVIF, on the eight development materials with one seed. For AVIF the files were chosen by PSNR, not by FLIP. The comparison with RTXNTC has no perceptual measure.
- ASTC has the six square block sizes only (not the eight non-square ones), and the same block size on every mip level. RTXNTC has one seed and its default settings.
- The eight development materials are not a held-out test. Every recipe was chosen with them in view, so their results favor codec A. The new materials of the clean tests are from ambientCG only, at one resolution, with one set of four maps. Six surfaces from other sources were tested with v2, with one seed.
- RTXNTC is better on some smooth materials with a regular pattern. Why is not proven.
- v3c runs in the Metal benchmark, the phone app and the Unity wall scene. v3sc runs in the first two only. Most Unity numbers and the screenshots are the first recipe.
- Codec B only ties ASTC. It is kept as a negative result, with two other side results, at the end of `docs/astc-vs-ours.md`.

## Run it

Measured with Python 3.15, PyTorch 2.15 and astcenc 5.7.1 on macOS (Apple silicon). Training uses MPS when it is there, then CUDA, then the CPU. The shader programs need macOS and Metal.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/fetch_assets.py        # astcenc (2 MB) and six CC0 materials (about 360 MB download)

for t in tests/test_*.py; do .venv/bin/python $t; done
```

Compress one material with the recipe I recommend, v3c, then decode it from the files and score every mip level:

```
.venv/bin/python compress.py --material textures/standin_bricks/material.json --recipe v3c
.venv/bin/python evaluate.py
```

The recipe fixes the rate (4.67 bits per pixel for the chain at 2048x2048) and is the config of the third clean test, value for value (`tests/test_recipes.py` checks it). It trains for 96,000 steps: about 33 minutes on the M5 Pro, a few minutes on an RTX 4080, where it uses the faster training loop. `--recipe v2` gives the recipe before it, and `--target-bpp 4.57 --mips` the first recipe. For a first try in a few seconds, add `--size 512 --steps 3000`.

The runs behind the headline table, the ASTC layouts, the 30-material benchmark and the figures: [`docs/reproduce.md`](docs/reproduce.md). Every run appends one line to a record file in `results/`, and the tables name the runs by id.

For the Unity demo, run `.venv/bin/python scripts/unity_export.py` once (it writes the uncompressed reference chain, which is not in the repo), then open `unity/` in Unity and press Play in `Assets/Scenes/Demo.unity`. The iPhone build, install, start and record transfer are in `scripts/unity_phone.py` (see its docstring); it needs Xcode, Unity's iOS module and a paired phone.

## Layout

| Path | What |
|---|---|
| `ntc/` | The codec: model, training, mip chain, file format, ASTC wrapper, metrics |
| `compress.py`, `evaluate.py` | Command line: train and write a file; decode a file and score it |
| `experiments/` | One script per experiment (`p0` to `p46`, with gaps) |
| `scripts/` | Reports, figures, plane renders, the cache simulation, shader drivers, the RTXNTC comparison |
| `phone/` | The Metal measurements as an iPhone app |
| `shader/` | Metal programs: decode timing, the mip chain with filtering, the texel cache prototype |
| `unity/` | The engine demo |
| `results/` | Run records, tables and figures |
| `docs/` | The history of the recipes, the decode cost, the Unity demo, how to reproduce the tables |
| `tests/` | Checks on the metrics, the file format, the mip chain and the cache rules |

## Other projects

Other neural texture codecs, with what each one reports: [`docs/other-projects.md`](docs/other-projects.md). I ran only RTXNTC myself. What the others have and this repo does not: fast compression, BCn output, latents the hardware can filter, and a maintained SDK.

## Prior work

- Vaidyanathan et al., "Random-Access Neural Compression of Material Textures", SIGGRAPH 2023, and NVIDIA's RTXNTC SDK. The latent grids, the small MLP, one grid for two mip levels and stochastic filtering come from there. The SDK also describes inference on sample, on load and on feedback; the texel cache here is related to the third.
- Belcour, "Neural Texture Compression using Hypernetworks", arXiv 2606.26913, 2026. Several decoder sizes on the same latents is that paper's idea. This repo measures it.
- Shi et al., "Neural Block Compression: Variable Bitrates Feature Blocks for Texture Representation", AAAI 2025.

## License

The code and documents are under the MIT license (`LICENSE`). The textures and tools have their own terms; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
