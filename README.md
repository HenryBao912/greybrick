# Greybrick: a small neural texture codec, measured against ASTC

**At the median, the same PSNR as ASTC in less than half the memory, and above NVIDIA's RTXNTC on quality per bit.** On the same NVIDIA GPU, RTXNTC decodes [13 times faster](#what-it-costs). A research prototype by one person. It is not a shipping SDK.

[![The interactive overview: an exploded drawing of one compressed material and a live comparison with ASTC](docs/figures/overview.png)](https://henrybao912.github.io/greybrick/)

**[Interactive overview](https://henrybao912.github.io/greybrick/)** · [Results](#result) · [v2 and the clean test](#a-second-recipe-v2-and-a-clean-test) · [v3](#a-third-recipe-v3-and-a-second-clean-test) · [Reproduce](docs/reproduce.md) · [Releases](https://github.com/HenryBao912/greybrick/releases)

The overview page runs the decoder in your browser and explains the method with pictures. This README is the full write-up: every table, every limit, and how to reproduce each number.

I built a photoreal Unreal environment, Hutong After Rain, and its textures were many and large. That is why I started to look at texture compression. This repo is a small rebuild of NVIDIA's neural texture compression, done to find out what the idea costs and where it stops paying. I had no machine learning experience before it, so it is also a learning project. The brick wall from that scene is the first material here.

How it works: a PBR material (color, normal, roughness, AO) is stored as one grid of 2-bit numbers plus a tiny neural network that turns them back into all eight channels. The repo trains that codec in PyTorch, measures it against ASTC on memory, quality and decode cost and against NVIDIA's RTXNTC on quality per bit, and runs it in Metal shaders on a laptop and on an iPhone, and in a Unity scene. The numbers below include the ones that go against it.

Two things surprised me:

- My own test set flattered me. On the eight materials I developed on, the codec looked level with RTXNTC. On 30 materials it had never seen, it lost.
- Less data on disk is not less GPU memory. The files are half the size of ASTC, but in the Unity scene the texel cache takes the saving back with up to eight materials.

The next goal was to beat RTXNTC. On the 30-material benchmark it is 0.8 dB ahead of this codec at the same memory, and the loss is on the easy materials. A second recipe, v2, came out of that work. In a clean test on 14 materials that no method had seen, v2 is above RTXNTC on 13 and level on one, by 1.3 dB at the median. On the 30 benchmark materials it is above on 25 of 30, by 1.1 dB at the median. On six surfaces of my own scene, which come from other sources, it is above ASTC on all six and above RTXNTC on five. v2 costs the same to decode on the laptop and the iPhone, and it runs in the Unity scenes. A third recipe, v3, fixes the one place where v2 was still behind: the small mip levels. In a second clean test, on 30 other new materials, v3 is above RTXNTC at level 0 on 25, by 1.2 dB at the median, and above at mip level 4 on all 30, for the mip levels that each file decodes itself ([the limit](#the-small-mip-levels-have-a-cheaper-rival)). Two cheaper arms of v3 then won a third clean test, on 30 more new materials: v3c has the decode cost of v2 at every level and is above RTXNTC on 28 of 30. The engine numbers below are the first recipe unless a line says v2, v3 or v3c.

The code, the tables and the figures call the main design "codec A". "Codec B" is a second design, kept as a negative result.

![128x128 crop of the hutong wall at about 4 bpp: original, ASTC, codec A with two decoder sizes, codec B](results/figures/crops_hutong_wall_2048.png)

## Result

Two sets of materials, all at 2048x2048 with a full mip chain and three seeds. The first set is the eight materials the codec was developed on. The second is a benchmark of 30 materials that were drawn at random before any of them was compressed, with the recipe frozen. Codec A is 4.57 bits per pixel for the whole chain. ASTC is astcenc 5.7.1 at `-exhaustive`. For each material it gets the best of five texture layouts and of every mix of the six square block sizes (540 mixes).

Against ASTC, codec A needs about half the memory for the same PSNR, and that holds on the benchmark. Against NVIDIA's RTXNTC, this recipe loses on the benchmark by about 0.8 dB at the same memory. A second recipe, v2, is above RTXNTC on both sets of new materials ([below](#a-second-recipe-v2-and-a-clean-test)).

| Against ASTC | eight development materials | 30 benchmark materials |
|---|---|---|
| ASTC memory for codec A's level-0 quality | 1.18x to 2.67x, median 2.23x, mean 2.10x | 0.90x to over 7.01x, median 2.04x, mean 2.16x |
| Level-0 quality at the same chain memory | +1.11 to +5.87 dB, median +4.20, mean +3.91 | -0.74 to +10.06 dB, median +3.20, mean +3.39 |
| Materials where codec A is above ASTC | 8 of 8 | 29 of 30 |
| Mip levels 0 to 5 above ASTC, all seeds | 144 of 144 | 536 of 540 |

![Bits per pixel that Greybrick, RTXNTC and ASTC need for the same level-0 quality, one row per development material](results/figures/headline.png)

The memory ratio uses the cheapest real ASTC mix that reaches codec A's quality, and that mix is then a little above it (0.03 to 1.05 dB on the eight). On a straight line between ASTC mixes, at exactly the same quality, the ratio on the eight is 1.13x to 2.63x, median 2.17x.

Plain ASTC is not the only alternative for the size of a download. Basis Universal stores ASTC blocks with entropy coding and unpacks them to standard ASTC on the device. On the 30 materials of the second clean test, with the best mix of layouts, block sizes and quality settings for each material, Basis needs 1.17 to 4.07 times the size of a v3 file for the same level-0 PSNR, 2.20 times at the median, and more on all 30. At this quality it makes an ASTC download 15% smaller at the median ([`results/figures/basis_table.md`](results/figures/basis_table.md), `experiments/p32_basis.py`).

That ratio is by PSNR of the stored maps, and it shrinks when the lit material is scored. I rendered the eight development materials under five light cases and compared the pictures with FLIP, a perceptual measure. There, Basis needs 1.29 times the size of a v3c file at the median, where PSNR gives 2.09 on the same files. The range is 0.26 to 2.51, and Basis is smaller on two of the eight, Tiles101 and WoodFloor051. At equal download size v3c has the lower error on six. My line for going on to new materials was 1.5, so I stopped there. One limit counts against codec A: each material has one exposure, and on the two smooth ones the highlight sets it, so the score there is almost the highlight alone. I did not measure another exposure. Tiles101 is also an extreme case: a quarter of it is almost a mirror, and there the score mostly tests the last 8-bit step of the normal. Without it the median is 1.32 ([`results/figures/flip_table.md`](results/figures/flip_table.md), `experiments/p39_flip.py`).

ASTC gets closer in the same test too. On the eight development materials it needs 2.61 times the size of a v3c file by PSNR, and 1.62 times for a mean FLIP error that is not higher (five light cases on level 0, whole chains counted), at the median. On the 30 new materials of the third clean test it is 2.65 times by PSNR. The range by FLIP is 0.51 to 3.19, and ASTC is smaller on one, Tiles101. There it has the higher error in four of the five light cases, and the fifth decides the mean. At equal memory v3c has the lower error on seven. These numbers are for the file alone. A game also needs the texel cache, and its size decides the result. With a cache of 2,512 tiles, v3c needs less memory than ASTC from 58 materials on, where PSNR gives 25. With 1,256 tiles it is 29, but then 58% of the pixels are on a coarser level in a view of eight walls. This is computed, not measured: with eight materials Unity measured more memory for the large cache than the formats give (129.3 against 109.9 MB). My line for building a scene with many materials was 32, so I stopped there. With a separate exposure for each light case the median is the same, and with 2,512 tiles the number of materials is 51 ([`results/figures/astc_flip_table.md`](results/figures/astc_flip_table.md), `experiments/p44_astc_flip.py`).

The small file also needs its decoder at run time. I tested the other way: decode the v3c file once, encode it to ASTC on the device, and render plain ASTC. With 1.25 times the GPU memory of ASTC at the same quality, the download is only 1.19 times smaller than the best Basis or ASTC download at the median of the eight, by PSNR. My line for a useful gain was 1.2 ([`results/figures/transcode_table.md`](results/figures/transcode_table.md), `experiments/p37_transcode.py`).

For the download alone, AVIF does better: at the same level-0 PSNR it needs 0.77 times the bytes of a v3c file at the median of the eight development materials (0.39 to 1.13), and v3c is smaller on only three of them. AVIF stores only level 0 here, because the device can make the mip levels. A GPU cannot sample an AVIF file, so it must be unpacked first, and this test says nothing about GPU memory ([`results/figures/avif_table.md`](results/figures/avif_table.md), `experiments/p42_avif.py`).

The five layouts, with the numbers for each: [`results/figures/astc_layouts_table.md`](results/figures/astc_layouts_table.md). With the one layout that an earlier version of this table used, the numbers on the eight are 2.30x and +4.74 dB.

Full table of the eight with run ids: [`results/figures/headline_table.md`](results/figures/headline_table.md). The long comparison, row by row, with the limits of each number: [`docs/astc-vs-ours.md`](docs/astc-vs-ours.md).

### The 30-material benchmark

The eight development materials are not a fair test, because the recipe was chosen with them in view. So I fixed a rule, drew 30 other materials with it, and committed the list before the first run: every ambientCG material that has the four maps and a 2K PNG download and is not one of the eight, shuffled with a fixed seed, the first 30 taken (`scripts/select_materials.py`, `textures/bench30/selection.json`). No material was looked at before the draw. One pick was replaced by the next reserve because its files are not square, and none was replaced because of a result. The codec A recipe is the headline recipe with no change. These runs were trained on an RTX 4080. The same recipe on that card gives the hutong wall within 0.02 dB of the laptop run at level 0.

![The same figure for the 30 benchmark materials](results/figures/bench30.png)

- ASTC is above codec A on one material, RoofingTiles011B (-0.74 dB at the same memory, 0.90x). WoodFloor024 is level with ASTC (+0.08 dB, 1.08x).
- The 7.01x of Fabric081A is a lower bound: no ASTC mix reaches codec A's quality on it, so the ratio uses the largest mix.
- RTXNTC is above ASTC on all 30.

Full table, per material and per category, with both ASTC baselines: [`results/figures/bench30_table.md`](results/figures/bench30_table.md). The PC, the versions and the times: [`results/bench30_environment.json`](results/bench30_environment.json).

### Against RTXNTC

I ran NVIDIA's RTXNTC SDK (v0.10.1 beta) on all 38 materials, on an RTX 4080, with the same mip chain as input and the same scoring. An RTXNTC file holds two sets of network weights, FP8 and INT8. I scored both from the same files, and the rows below use the better one, INT8. Codec A minus RTXNTC at codec A's memory, level 0:

| | eight development materials | 30 benchmark materials |
|---|---|---|
| Codec A better | 5 | 9 |
| RTXNTC better | 3 | 17 |
| Level (under 0.2 dB) | 0 | 4 |
| Codec A minus RTXNTC | -2.48 to +1.23 dB, median +0.32, mean -0.31 | -4.59 to +2.22 dB, median -0.83, mean -0.84 |
| RTXNTC memory for codec A's quality | 0.60x to 1.30x, median 1.08x | 0.40x to 1.57x, median 0.81x |

RTXNTC wins the benchmark against this recipe. On the eight development materials the two looked level, and that was the view from materials the recipe had seen.

Where codec A loses is not random. The easier a material is for ASTC, the more codec A loses to RTXNTC (rank correlation -0.71 over the 30). On the seven materials where ASTC is above 36 dB at this memory, RTXNTC is better on all seven, by 1.8 to 4.6 dB. On the other 23 the count is 9 for codec A, 10 for RTXNTC and 4 level. All six Tiles materials go to RTXNTC. This is a pattern in the rows, not a tested claim.

RTXNTC also compresses much faster: 13 to 57 s per material on the RTX 4080, against about five minutes for codec A on the same card or on an Apple M5 Pro.

The limits of this test: RTXNTC had one seed and its default training length. I ran six of its latent shapes, and none lands on 4.57 bpp, so its value there is a straight line between two measured runs. Tables: [`results/figures/rtxntc_table.md`](results/figures/rtxntc_table.md) for the eight, with RTXNTC against ASTC at every rate, and the benchmark table above for the 30.

### A second recipe, v2, and a clean test

After the benchmark I looked for what holds codec A back. The shape of the grid mattered little. The training mattered more. One decoder served every mip level, so more training for level 0 cost quality on the small levels, and the other way round. A deeper decoder and more texels in each step helped too. The v2 recipe changes four things:

- Two grids for each pair of mip levels in place of one: 6 channels at half resolution with 2 bits, and 4 channels at quarter resolution with 4 bits. The decoder reads the 4 nearest vectors of the first grid side by side, as before, and a bilinear blend of the second.
- A 64,48,32 decoder for levels 0 and 1, and a second decoder of the same size for the smaller levels.
- Level 0 gets 60% of each training step and level 1 gets 15%. Before, they got 50% and 25%.
- 65,536 texels per step in place of 16,384.

The file is 4.60 bits per pixel for the whole chain, against 4.57 for the headline recipe. The decoder has the same multiply count per texel (7,424), plus one bilinear blend of 4 values.

I chose these settings on the eight development materials only. Then I tested them one time on 14 new materials: the reserve list of the benchmark draw, which no method had compressed before. Before the first run I froze the recipe, fixed the measure and committed both. The measure is v2 minus RTXNTC (INT8) at level 0 at the same memory. I ran the report once.

| 14 reserve materials, level 0, three seeds | v2 | headline recipe |
|---|---|---|
| Minus RTXNTC at the same memory | +0.15 to +1.81 dB, median +1.28, mean +1.10 | -1.94 to +1.57 dB, median -0.04, mean -0.19 |
| Codec A better / RTXNTC better / level | 13 / 0 / 1 | 6 / 6 / 2 |
| RTXNTC memory for the same quality | 1.04x to 1.76x, median 1.27x | 0.58x to 1.35x, median 0.99x |
| Over ASTC at the same memory | +3.83 to +6.11 dB, median +4.97 | +1.81 to +4.57 dB, median +3.74 |
| ASTC memory for the same quality | 2.07x to 3.62x, median 2.65x | 1.56x to 2.81x, median 2.21x |

v2 is above RTXNTC on this test. But these 14 are kinder to codec A than the benchmark was: the headline recipe is level with RTXNTC here, and it lost by 0.8 dB on the 30. So I ran v2 on the 30 too, with no change. That is not a clean test, because I knew where the headline recipe lost on them when I looked for changes.

| 30 benchmark materials, level 0, three seeds | v2 | headline recipe |
|---|---|---|
| Minus RTXNTC at the same memory | -0.90 to +2.38 dB, median +1.12, mean +0.99 | -4.59 to +2.22 dB, median -0.83, mean -0.84 |
| Codec A better / RTXNTC better / level | 25 / 2 / 3 | 9 / 17 / 4 |
| RTXNTC memory for the same quality | 0.75x to 1.61x, median 1.27x | 0.40x to 1.57x, median 0.81x |
| Over ASTC at the same memory | +2.23 to +11.49 dB, median +4.92 | -0.74 to +10.06 dB, median +3.20 |
| ASTC memory for the same quality | 1.59x to over 6.96x, median 2.64x | 0.90x to over 7.01x, median 2.04x |

The easy materials were where the headline recipe lost. On the seven where ASTC is above 36 dB, RTXNTC was better on all seven. With v2 the count is 4 for v2, 1 for RTXNTC and 2 level. RTXNTC is still better on two materials: Tiles114 (-0.90 dB) and DiamondPlate006A (-0.80).

Both sets are from ambientCG. For a set from another source I took the six other surface materials of my Unreal scene, Hutong After Rain. They are mostly assets from online libraries, so their files and pictures are not in this repo. Only the numbers are. The measure, v2 against ASTC, was fixed before the first run, and no setting was changed.

| 6 surfaces of the scene, level 0, one seed | v2 | headline recipe |
|---|---|---|
| Over ASTC at the same memory | +4.07 to +5.25 dB, median +4.50 | +1.44 to +4.49 dB, median +3.57 |
| ASTC memory for the same quality | 2.45x to 2.79x, median 2.53x | 1.42x to 2.35x, median 2.35x |
| Minus RTXNTC at the same memory | -0.43 to +1.96 dB, median +1.43, mean +1.21 | -3.40 to +1.24 dB, median +0.43, mean -0.04 |
| Codec A better / RTXNTC better / level | 5 / 1 / 0 | 5 / 1 / 0 |

RTXNTC is better on the roof tiles (GreyRoofTiles, -0.43 dB), the easiest of the six. Three of the six have no AO map, so their AO is constant white.

A second person reproduced the clean test in part. From a fresh clone of this repo, on a PC with an RTX 5080, the frozen v2 gave the published level-0 values of five reserve materials within 0.04 dB, with files of the same size ([`docs/friend-run.md`](docs/friend-run.md), `results/runs_friend.jsonl`). On a rented RTX 4090 under Linux the same check gave six of seven runs inside the limit; Tiles101 with the old training loop was 0.03 dB outside it (`results/runs_pod.jsonl`).

The limits:

- Mip level 4 (128x128) is below RTXNTC with v2, by 1.8 dB at the median on the 14 and by 2.0 dB on the 30. Over levels 0 to 5, v2 is above on 69 of 84 and on 142 of 180. The third recipe, v3, is for this ([below](#a-third-recipe-v3-and-a-second-clean-test)).
- The tested v2 takes about 11 minutes per material on the RTX 4080. A training loop with the same arithmetic and fewer waits between the GPU and the CPU takes 220 s, and gives the same result within seed noise in a test with three seeds (`experiments/p23_fast_v2.py`). RTXNTC took 13 to 20 s on the 14.
- The decode cost, phone and Unity numbers in this README are the headline recipe unless a line says v2. v2 has its own lines under What it costs and under The Unity demo.
- RTXNTC had one seed and its default training, and its value at 4.60 bpp is a straight line between two measured runs. At level 0 the seeds of v2 differ by 0.01 to 0.25 dB on the 14, and by up to 0.57 dB (median 0.05) on the 30.
- The 44 ambientCG materials are from one source, at one resolution, with one set of four maps. The six surfaces of the scene are the only test from another source, and they have one seed.

Tables per material: [`results/figures/reserves_table.md`](results/figures/reserves_table.md) for the 14, [`results/figures/bench30_v2_table.md`](results/figures/bench30_v2_table.md) for the 30 and [`results/figures/hutong_table.md`](results/figures/hutong_table.md) for the six surfaces. The drivers, with the frozen recipe: `experiments/p20_reserves.py` and `experiments/p21_bench30_v2.py`. The runs that led to v2 are the `p19_` records in `results/runs.jsonl` and `results/runs_pc.jsonl`.

### A third recipe, v3, and a second clean test

v2 had one clear weak point. At mip level 4 it was about 2 dB below RTXNTC in every test. To find the cause I screened eight changes on two development materials, with three seeds each. A second person ran these on an RTX 5080, from a clone of this repo ([`docs/friend-run.md`](docs/friend-run.md)). One change stood out: the grids of the small levels were too coarse. From mip level 4 on, one grid cell covered 2x2 texels where it could cover one.

v3 is v2 with three changes:

- The first grid has twice the resolution for mip levels 4 and smaller. These grids are small, so the file grows by 0.075 bits per pixel.
- The decoder of mip levels 2 and smaller is 96,64,32 in place of 64,48,32. This gave 0.3 to 0.8 dB at levels 2 to 5 in the screening.
- Training uses TF32 arithmetic on the GPU. It is 16% shorter and I found no loss.

The file is 4.69 bits per pixel for the whole chain. A second arm, v3s, is v3 with a smaller decoder (48,32,24) for levels 0 and 1. It asks what a cheaper decode costs in quality.

The 14 reserves were used, so I drew a second set of 30 new materials with the same rule and another seed (`scripts/select_holdout2.py`). ASTC and RTXNTC ran on them first, and nobody read those records. Then I froze both arms, wrote the win rule and the report, and committed all of it before the first run. The rule: v3 wins if the median and the mean of v3 minus RTXNTC (INT8) at level 0 are both above +0.2 dB and more materials are above than below. The report ran one time.

| 30 new materials, three seeds | v3 | v3s | v2 (one seed) |
|---|---|---|---|
| Level 0 minus RTXNTC at the same memory | -1.59 to +2.61 dB, median +1.20, mean +1.02 | -2.05 to +2.17 dB, median +1.03, mean +0.79 | -1.56 to +2.61 dB, median +1.27, mean +1.08 |
| Codec A better / RTXNTC better / level | 25 / 4 / 1 | 24 / 4 / 2 | 25 / 5 / 0 |
| Mip level 4 minus RTXNTC | +3.17 to +17.89 dB, median +6.75 | +1.36 to +17.28 dB, median +6.75 | -5.77 to +13.54 dB, median -1.03 |
| Mip level 4: better / worse / level | 30 / 0 / 0 | 30 / 0 / 0 | 6 / 21 / 3 |
| Levels 0 to 5 above RTXNTC | 166 of 180 | 162 of 180 | 139 of 180 |
| RTXNTC memory for the same level-0 quality | 0.68x to 2.05x, median 1.27x | 0.60x to 1.97x, median 1.23x | 0.68x to 2.07x, median 1.30x |
| Over ASTC at the same memory | +1.91 to +11.81 dB, median +4.88 | +1.40 to +11.29 dB, median +4.74 | +1.84 to +11.70 dB, median +4.85 |
| ASTC memory for the same quality | 1.56x to 5.56x, median 2.60x | 1.43x to 5.13x, median 2.40x | 1.56x to 5.68x, median 2.65x |
| Chain bits per pixel | 4.692 | 4.680 | 4.597 |

By the rule, v3 wins and v3s wins. Mip level 4 is no longer behind: it is above RTXNTC on all 30. That is against the levels that the RTXNTC file decodes itself, and [a device can make better ones](#the-small-mip-levels-have-a-cheaper-rival).

What v3 does not do: it is not better than v2 at level 0. The difference is +0.02 dB at the median, and v3 uses 2% more memory. All of its gain is at the small levels: about +0.4 dB at levels 2 and 3, and +8.4 dB at level 4. So the level-0 line of this table is the v2 result again, now on a third set of new materials.

v3s is 0.19 dB below v3 at level 0 at the median, and 0.69 dB at the most. For that, its decoder of levels 0 and 1 has 4,416 multiplies per texel in place of 7,424.

The decode cost, measured in Metal with trained files (`experiments/p30_v3_shader.py`). M5 Pro and iPhone 17 Pro Max, half precision, the mean of two run orders:

| | v2 | v3 | v3s |
|---|---|---|---|
| M5 Pro, every texel of level 0 at 2048x2048 | 11.27 ms | 11.27 ms | 6.80 ms |
| M5 Pro, 1080p, every pixel between levels 0 and 1 | 50.6 ms | 50.9 ms | 32.0 ms |
| M5 Pro, 1080p, every pixel between levels 1 and 2 | 51.0 ms | 85.8 ms | 73.9 ms |
| iPhone, every texel of level 0 at 2048x2048 | 48.2 ms | 49.9 ms | 28.2 ms |
| iPhone, 1080p, every pixel between levels 0 and 1 | 228.9 ms | 229.0 ms | 140.0 ms |
| iPhone, 1080p, every pixel between levels 1 and 2 | 241.6 ms | 368.2 ms | 301.3 ms |

At levels 0 and 1, v3 costs the same as v2, and v3s is 1.6 to 1.7 times faster. At the smaller levels the larger decoder costs 1.75 times more per texel than v2's, and it shows in scenes that decode those levels for each pixel. With a texel cache the small levels are 6% of the texels of a chain. The finer grids add no multiplies.

The limits:

- RTXNTC is better on four of the 30 with v3: WoodFloor059 (-1.04 dB), WoodFloor021 (-0.72), Bamboo002B (-1.59) and Bamboo001A (-0.72). All four are easy materials with a regular pattern, as on the benchmark.
- The larger decoder of the small levels makes those levels slower to decode (the table above). v3c, below, does not have it.
- Unity does not read v3 or v3s files, because their small levels need a second decoder size. It reads v3c files ([below](#the-same-result-with-the-decode-cost-of-v2-v3c-and-v3sc)). The Metal benchmark and the phone app read v3 and v3s.
- RTXNTC had one seed and its default training. When I ran RTXNTC with the same seed on another GPU, level 0 moved by up to 0.4 dB and levels 4 and 5 by up to 1.5 dB (`results/rtxntc_int8_runs_pod.jsonl`). The level-4 margin of v3 is several times that.
- At level 0 the seeds of v3 differ by 0.01 to 0.18 dB (median 0.06) on the 30.
- The 30 are from ambientCG again: one source, one resolution, one set of four maps.

Table per material: [`results/figures/holdout2_table.md`](results/figures/holdout2_table.md). The driver, with the frozen arms and the rules: `experiments/p29_v3.py`. The screening that led to v3: the `p27_` records in `results/runs_friend.jsonl`.

#### The same result with the decode cost of v2: v3c and v3sc

The decode times above show the price of v3: its larger decoder makes mip levels 2 and smaller 1.75 times more costly per texel. The finer grids are what lifts mip level 4, and they add no multiplies. So two more arms keep the grids and go back to v2's decoder (64,48,32) for the small levels:

- v3c: v3 with the 64,48,32 decoder at every level. It has the multiply count of v2 at every level (7,424).
- v3sc: v3s with the same change. 4,416 multiplies at levels 0 and 1, and 7,424 below.

Both passed a check on the eight development materials first, by a rule that was fixed before it. Then they ran on a third set of 30 new materials (`scripts/select_holdout3.py`), with v3 and v2 next to them. As before, the baselines were sealed, and the arms, the rule and the report were committed before the first run. The report ran one time.

| 30 other new materials, three seeds | v3c | v3sc | v3 | v2 (one seed) |
|---|---|---|---|---|
| Level 0 minus RTXNTC at the same memory | -1.26 to +2.71 dB, median +1.25, mean +1.13 | -1.80 to +2.70 dB, median +1.11, mean +0.93 | -1.28 to +2.69 dB, median +1.23, mean +1.10 | -1.30 to +2.80 dB, median +1.28, mean +1.18 |
| Codec A better / RTXNTC better / level | 28 / 2 / 0 | 26 / 3 / 1 | 27 / 2 / 1 | 28 / 1 / 1 |
| Mip level 4 minus RTXNTC, median | +7.03 dB | +6.96 dB | +7.54 dB | -1.45 dB |
| Mip level 4: materials above RTXNTC | 30 of 30 | 30 of 30 | 30 of 30 | 8 of 30 |
| Levels 0 to 5 above RTXNTC | 170 of 180 | 164 of 180 | 170 of 180 | 147 of 180 |
| Over ASTC at the same memory, median | +4.78 dB | +4.58 dB | +4.77 dB | +4.78 dB |
| ASTC memory for the same quality, median | 2.65x | 2.59x | 2.64x | 2.72x |
| Chain bits per pixel | 4.672 | 4.660 | 4.692 | 4.597 |
| Multiplies per texel, levels 0 and 1 / smaller levels | 7,424 / 7,424 | 4,416 / 7,424 | 7,424 / 12,288 | 7,424 / 7,424 |

By the rule, both arms win, and v3 wins a second time on new materials.

The price of the smaller decoder is small. At levels 0 and 1, v3c is equal to v3 (0.00 dB at the median). At levels 2 to 5 it is 0.3 to 0.7 dB below v3, and it stays 1.9 to 11 dB above RTXNTC's own levels there. v3sc is 0.16 dB below v3c at level 0 at the median, and 0.78 dB at the most.

So v3c is the recipe I would use: the level-0 quality of v2 and v3, the mip level 4 of v3 within 0.6 dB, the decode cost of v2 at every level, and a file that is a little smaller than v3's. v3sc is the choice when decode time counts more than 0.2 dB.

The decode cost of v3c and v3sc, measured in the same Metal decoder as v3 (`experiments/p34_v3c_shader.py`). M5 Pro, half precision, trained files of Rock035, the mean of two run orders. What I expected was written in the script before the first run: v3c within 3% of v2 in every scene, and v3sc equal to v3s at levels 0 and 1.

| M5 Pro | v2 | v3c | v3sc | v3 | v3s |
|---|---|---|---|---|---|
| Every texel of level 0 at 2048x2048 | 11.27 ms | 11.27 ms | 6.81 ms | 11.28 ms | 6.80 ms |
| 1080p, every pixel between levels 0 and 1 | 51.9 ms | 50.8 ms | 31.5 ms | 51.0 ms | 32.3 ms |
| 1080p, every pixel between levels 1 and 2 | 53.1 ms | 51.1 ms | 46.1 ms | 86.0 ms | 73.0 ms |
| 1080p, a ground plane, trilinear | 43.1 ms | 42.4 ms | 37.3 ms | 70.4 ms | 62.8 ms |

v3c costs what v2 costs. It is within 3% of v2 in three scenes, and 3.8% below it in the fourth, where one v2 record was high. By the least frame time of each record, v3c is within 0.1% of v2 in all four scenes. (For v2 that least time is the same within 0.1% in this run, in the first run and in the v3 timing above.) v3sc costs what v3s costs at levels 0 and 1, and it is below v2 in every scene. I expected 41 to 42 ms for v3sc between levels 1 and 2. It is 46 ms. In every record, every texel is within 1 step of 255 of the PyTorch decode.

The table is the second of two runs (records r2459 to r2538). In the first run (r2379 to r2458) other programs were open on the Mac, and its two run orders differ by up to 20%. It is kept. In it too, v3c is not slower than v2 by more than 3% in any scene.

On an iPhone 17 Pro Max, with the hutong wall, half precision and the mean of two run orders after a warm-up pass (`experiments/p38_phone_v3c.py`, records r2545 to r2572):

| iPhone | v2 | v3c | v3sc | v3s |
|---|---|---|---|---|
| Every texel of level 0 at 2048x2048 | 51.2 ms | 51.9 ms | 31.1 ms | 31.3 ms |
| 1080p, every pixel between levels 0 and 1 | 239.8 ms | 244.7 ms | 150.2 ms | 154.3 ms |
| 1080p, every pixel between levels 1 and 2 | 244.0 ms | 249.6 ms | 205.5 ms | 317.5 ms |

The result is the same as on the laptop: v3c is within 3% of v2, and v3sc is within 3% of v3s at levels 0 and 1. The phone slows down during a run, by 8% to 10% for v2 between the two orders. I wrote the expected result before the run, but the run started four minutes before I committed it, so the git history does not prove the order.

The limits:

- RTXNTC is better than every recipe on two of these 30: Wicker011B (-1.26 dB with v3c) and TactilePaving004 (-0.21).
- v3c and v3sc are timed with one material on each device, Rock035 on the laptop and the hutong wall on the phone. The Mac was not fully idle in either run. The phone has one run.
- At level 0 the seeds of v3c differ by 0.00 to 0.28 dB (median 0.04) on the 30.
- These 30 are from ambientCG too.

Table per material: [`results/figures/holdout3_table.md`](results/figures/holdout3_table.md). The driver, with the arms and the rules: `experiments/p31_v3c.py`.

#### The small mip levels have a cheaper rival

All the numbers above for the small mip levels compare the levels that each file decodes itself. A device can also make them from the decoded level 0 with a box filter. I tried this on the eight development materials, for v3c and for RTXNTC (INT8 weights), with one seed each. RTXNTC ran at 4.03 and 5.37 bits per pixel for the chain, and v3c is at 4.67.

For v3c, made levels 1 to 3 are better than its own on all eight, but at levels 4 and 5 two materials (WoodFloor051 and Fabric061) lose 2.2 to 4.3 dB. For RTXNTC, made levels 1 to 5 are better than its own on all eight. Against RTXNTC levels made this way, v3c's own levels 2 to 5 are 1.0 to 6.3 dB behind at the median. So my lead over RTXNTC at the small levels holds only for the levels that each file decodes itself. The lead at level 0 does not change.

Tables: [`results/figures/made_mips_table.md`](results/figures/made_mips_table.md) for v3c and [`results/figures/rtxntc_made_mips_table.txt`](results/figures/rtxntc_made_mips_table.txt) for RTXNTC. The rules were written before the runs: `experiments/p43_mips.py` and `scripts/rtxntc_mips.py`.

### Where the gain is small

The gain depends on the material. On the benchmark it runs from below ASTC to more than 7x. Two of the eight development materials gain little: the wood floor (WoodFloor051, 1.18x) and the Bricks059 wall (1.43x). The score is the error over all eight channels together, and a single map can be below ASTC: at equal memory that is so on 4 of 32 maps (normal, roughness and AO of the wood floor, roughness of Bricks059). I predicted which materials would gain most from how much their maps repeat each other, and the prediction failed (rank correlation 0.38).

I tried to fix the highlight with the training loss: double weight on the normal, or on the normal and roughness. The wood floor gets 4% and 8% better in the lit picture, and Rock035 gets 3% to 4% worse, so one fixed set of weights is not the answer (`experiments/p41_map_weights.py`, [`results/figures/map_weights_table.md`](results/figures/map_weights_table.md)).

## What it costs

The 2.2x above is the size of the compressed data. It becomes a saving of GPU memory at run time only if the renderer never holds the decoded textures, and in the engine test below it does not become one with up to eight materials.

ASTC is decoded and filtered by the GPU hardware. Codec A runs a network for every texel it reads. Measured on an Apple M5 Pro laptop GPU:

| | codec A, 64,64 decoder | 32,32 | 16,16 | ASTC |
|---|---|---|---|---|
| One decode per pixel, 2048x2048 | 10.4 ms | 4.2 ms | 1.4 ms | 0.074 ms |
| Trilinear filtering, 1080p (8 decodes per pixel) | 54.5 ms | 18.6 ms | 7.4 ms | about 0.2 ms |

One decode per pixel is 140, 56 and 19 times the cost of ASTC for the three decoders. Compression is slow too: about five minutes per material, against 14 to 41 s for an ASTC chain at `-exhaustive`.

The second recipe, v2, costs the same to decode. Its shader reads two grids and runs one of two decoders, but the multiply count per texel is the same. On the laptop it is within 3% of the first recipe in every scene. On the iPhone 17 Pro Max it is within 3% too, when the two run in both orders. The phone slows down by 10% to 15% within a minute or two of this work, so the order matters more than the recipe there. Records `r2116` to `r2148`; the shader is `shader/v2_bench.swift`, and on the phone it is the "v2 decode" stage of `phone/`.

**Against RTXNTC on the same GPU.** On an RTX 4090, with both codecs as Vulkan compute shaders and the same work (every texel of a 2048 chain decoded one time into textures, GPU timestamps, 100 passes, two run orders), codec A v3c takes 3.76 ms and RTXNTC takes 0.29 ms. RTXNTC is 12.9 times faster. Without NVIDIA's cooperative vectors it takes 1.13 ms, which is 3.3 times faster. The two decoders have the same size (8,192 multiplies for each texel), so the difference is how the multiplies run: RTXNTC stores 8-bit weights and uses the GPU's matrix hardware, and codec A runs float dot products in a plain shader. I expected 1.5 to 4 times and wrote that down before the run (`experiments/p35_vulkan_decode.py`, records k0001 to k0040).

**Where the gap comes from.** I then ran the same v3c file through five other versions of the decoder on an RTX 4090, to see which part of RTXNTC's design makes it fast (`experiments/p36_fast_decode.py`, records k0041 to k0080). The work and the timer are the same. In this session the plain shader takes 3.95 ms and RTXNTC takes 0.30 ms.

| Decoder of codec A | Whole chain | Against RTXNTC |
|---|---|---|
| Plain shader, 16-bit floats (the one above) | 3.95 ms | 13.0 times slower |
| Cooperative vectors, the same 16-bit weights | 3.65 ms | 12.0 times slower |
| Cooperative vectors, 8-bit floats | 4.89 ms | 16.1 times slower |
| Packed 8-bit integer dot products, no cooperative vectors | 2.55 ms | 8.4 times slower |
| Cooperative vectors, 8-bit integers | 0.58 ms | 1.9 times slower |
| No network: latents, positions and the write only | 0.06 ms | |

The network is almost all of the cost. Reading the latents takes 2% of the plain shader's time. Cooperative vectors do not help with the float weights of the file. One version is fast: 8-bit integer weights and 8-bit integer values between the layers, through cooperative vectors. It is 6.8 times faster than the plain shader and 1.9 times slower than RTXNTC.

That version is not trained. Its weights are the file's weights rounded to 8 bits, and at level 0 of this material it has 30.82 dB where the file has 32.10 dB. So most of the gap is float arithmetic, and the next step is to train with 8-bit arithmetic and measure what quality is left. Two things I cannot explain yet. The 8-bit float version is slower than the plain shader, and RTXNTC uses the same type and is fast. And my packed integer version is 2.2 times slower than RTXNTC's own (1.17 ms). Most of my guesses before the run were wrong, and they are in the script: I expected cooperative vectors to help with float weights too.

**What the fast version costs in quality.** I then trained v3c again on the same material, with the 8-bit arithmetic of the fast decoder in the training loop from half of the steps (`experiments/p36b_q8_train.py`, records r2539 to r2543). The file is 4.64 bpp, because the weights are stored as 8 bits.

| v3c on Rock035, 2048x2048 | Level 0 | Level 4 |
|---|---|---|
| Float weights (the released recipe) | 32.10 dB | 46.64 dB |
| The same file rounded to 8 bits, no training | 30.89 dB | 37.30 dB |
| The same file, its decoders trained on for 10% of a run | 31.50 dB | 42.26 dB |
| Trained with 8-bit arithmetic from half of the run | 31.74 dB | 44.89 dB |

Training brings most of the loss back. The fast decoder costs 0.37 dB at level 0 and 1.76 dB at level 4. I guessed 0.05 to 0.3 dB at both levels, so level 4 is far outside my guess. At level 0 the loss comes from the 8-bit weights. At level 4 about half of it comes from the 8-bit values between the layers. The 30.89 dB here is the 30.82 dB above with the cuts of the layers taken from another sample of texels.

I then timed the trained file on an RTX 4090, in a new session with the untrained version and RTXNTC next to it (`experiments/p36d_trained_decode.py`, records k0081 to k0108). The trained file takes 0.58 ms, the untrained version takes 0.58 ms, and RTXNTC takes 0.29 ms. Training does not change the speed. With a file that is trained for it, the fast decoder is 2.0 times slower than RTXNTC. Over the whole chain the output of the timed shader is 80.7 dB from the PyTorch decode, and its level 0 PSNR is the same as the record to three decimals (31.74 dB). My guesses for this run were right.

I tried two changes to the training, each with a rule written before the run. Neither passed. 8-bit arithmetic from the first step is 0.38 dB worse at level 0. Using the whole 8-bit range between the layers gains 0.07 dB at level 0 and 0.22 dB at level 4, which is under the limits of 0.1 dB and 0.3 dB.

**The same recipe on the eight development materials.** One material is not enough, so I ran the float recipe and the 8-bit recipe on all eight, on one rented RTX 4090 (`experiments/p36c_q8_dev.py`, records p0012 to p0035). The rule was written before the first run. The 8-bit recipe is ready for a clean test against RTXNTC if the median loss at level 0 is at most 0.6 dB and no material loses more than 1.25 dB.

| Loss of the 8-bit recipe | Float, level 0 | Loss, level 0 | Loss, level 4 |
|---|---|---|---|
| Tiles101 | 42.83 dB | 1.67 dB | 4.02 dB |
| WoodFloor051 | 46.83 dB | 1.11 dB | 2.48 dB |
| Fabric061 | 35.21 dB | 0.51 dB | 2.33 dB |
| Bricks059 | 35.41 dB | 0.40 dB | 1.53 dB |
| Rock035 | 32.03 dB | 0.33 dB | 1.91 dB |
| Bark012 | 31.30 dB | 0.30 dB | 0.89 dB |
| Hutong wall | 34.92 dB | 0.29 dB | 1.76 dB |
| Ground054 | 32.11 dB | 0.17 dB | 1.23 dB |

The median loss at level 0 is 0.37 dB, and that part of the rule holds. Tiles101 loses 1.67 dB, so the other part does not. By the rule the 8-bit recipe is not ready. I did not change it and run it again.

The loss is largest on the two materials where the float recipe is most exact, and it grows at the small levels on every material. The median is 1.84 dB at level 4 and 2.49 dB at level 5. My guesses were right for five of the eight materials. The other three lost less than I guessed. I expected the wood floor to break the limit and was not sure about Tiles101. The wood floor passed and Tiles101 did not.

A shader check on the Mac, with the packed integer version of the same decoder, passed for all 12 trained files (81.0 to 87.5 dB from the PyTorch decode). The float runs on the rented card agree with the records of my PC within 0.11 dB at level 0. Tiles101 and Rock035 are means of three seeds, and the others have one seed.

These are development materials, so this is not a result for the codec. The quality comparison with RTXNTC is with float weights, and it is not repeated with this decoder.

So a renderer cannot sample this codec per pixel the way it samples ASTC. The repo has three ways around that:

- **A texel cache.** Decode each texel once when it comes into view, into an ordinary texture, and let the hardware filter that. At 1080p on the laptop it costs 1.5 times ASTC's sampling with a still camera and 2.2 to 3.5 times with a moving one. On an iPhone 17 Pro Max it costs 1.7 times and 2.3 to 4.0 times, plus about 1 ms of CPU per frame. The price is the cache itself: 22 MB or more of uncompressed texels.
- **Stochastic filtering.** One decode per pixel with a random texel choice. It is above ASTC after 8 averaged frames and 3 to 9 dB below it in one frame, so it needs temporal anti-aliasing.
- **Decode once at load.** It saves download and file size, and no runtime memory.

Every number, the GPU clock control behind the ASTC value, and the phone table: [`docs/decode-cost.md`](docs/decode-cost.md).

## The Unity demo

`unity/` is a Unity 6 project. It loads the headline file of the hutong wall, decodes all 12 mip levels with an HLSL compute shader in 59 to 83 ms, and shows seven modes, switched with keys 1 to 7: original, ASTC at the same size, ASTC at the same quality, codec A decoded at load, codec A decoded per pixel, codec A through the texel cache, and the same with the cache stored as ASTC.

![Unity demo, mode 6: codec A through the texel cache](results/figures/unity/screen/mode_6.png)

The compute decoder was checked against the PyTorch decode on every value of every level: 828 of 44,739,240 values differ, each by 1 of 255. A second scene puts 1, 2, 4 and 8 materials on screen with one shared cache, against ASTC at the same quality. The results go against the codec:

| | ASTC | Codec A, texel cache |
|---|---|---|
| GPU memory, 8 materials, cache of 628 tiles | 42.1 MB | 43.4 MB |
| The same, cache of 2,512 tiles | 42.1 MB | 109.6 MB |
| Frame time, still camera | 0.11 to 0.23 ms | 0.3 to 0.65 ms |
| Frame time, walking past new materials | 0.11 to 0.23 ms | 0.9 to 1.5 ms |

- **No memory saving up to eight materials.** A decoded tile in the cache is uncompressed, about eight times ASTC at the same quality. By arithmetic the cache breaks even with ASTC at 9 to 35 materials, by its size. That is at equal PSNR. For a mean FLIP error that is not higher, it is 29 materials with 1,256 tiles and 58 with 2,512.
- **A cache stored as ASTC helps, but not enough.** The break-even moves to 7 to 22 materials, and the second compression costs 0.7 to 2.9 dB on level 0.
- **New materials pop in**, and there is no anisotropic filtering.
- **On an iPhone 17 Pro Max** the scene holds 120 Hz with ASTC textures and with the cache. In GPU time the cache costs 3.1 to 7.8 times ASTC with a still camera and 3.4 to 10.9 times with a moving one.
- **The second recipe, v2, runs in both scenes too.** Its decoder matches PyTorch (821 of 44,739,240 values differ, each by 1 of 255). On the iPhone it holds 120 Hz and costs the same as the first recipe when the two run in both orders. On the laptop it costs 4% to 17% more frame time in the walk with eight materials, because its Unity shader is not tuned. For the quality of v2, ASTC needs 53.8 MB for eight materials, so the small cache (43.6 MB) is now below ASTC. The large cache is still twice ASTC.
- **v3c runs in the wall scene.** The v2 decoder reads it with one new value. It matches PyTorch (696 of 44,739,240 values differ, each by 1 of 255), and its mip level 4 is 49.62 dB where the v2 file of the same wall has 40.21. Decode in every pixel costs the same as v2 in the built player: 155 and 152 ms at level 0, against 157 and 149 ms. The scene with eight materials has no v3c files yet.

The same section with all its numbers and limits: [`docs/engine-summary.md`](docs/engine-summary.md). The full write-up with every check and timing: [`docs/unity-demo.md`](docs/unity-demo.md). The phone table: [`results/figures/unity_phone_table.md`](results/figures/unity_phone_table.md).

## How the codec works

- One latent grid at half the texture's resolution, 8 channels, 2 bits per value.
- To decode a texel, a 64,64 MLP (8,328 weights, stored as 16-bit floats) reads the 4 nearest latent vectors, a position code and the mip level, and returns all 8 channels at once.
- Compression is training: the grid and the MLP are fitted to one material. The file is the grid plus the weights.
- One grid serves two mip levels, and the smaller grids use 4 bits. The whole chain adds 13% to level 0. An ASTC chain adds 33%.
- One file can carry a second, cheaper decoder for the same latents (0.1% to 0.3% more file).

Part of the gain is that ASTC compresses each texture alone, while one set of latents stores what the maps share.

## What is not here

- One phone, a high-end one, in short runs of two to six minutes at 1080p off screen. No Android device, no mid-range phone, no long session, no power draw. Every other runtime number is from one laptop GPU.
- The texel cache in Unity is measured with up to eight materials. More than eight, a better encoder for the compressed cache, a rule against pop-in and anisotropic filtering are not done. The Unity scene ran on one iPhone, in one round of about six minutes.
- Quality is PSNR and normal angle, with an SSIM check at one rate. The only perceptual tests are FLIP against Basis, ASTC and AVIF, on the eight development materials with one seed. For AVIF the files were chosen by PSNR, not by FLIP. The comparison with RTXNTC has no perceptual measure.
- ASTC has the six square block sizes only (not the eight non-square ones), and the same block size on every mip level. RTXNTC has one seed and its default settings.
- The eight development materials are not a held-out test. The grid and the decoder were tuned on the hutong wall. The later choices (the mip chain, the second decoder, decay 2 against decay 4) were compared on all eight before the headline recipe was fixed: about 12 training runs on each ambientCG material and more on the stand-in bricks. The 30 benchmark materials are held out, but they are from one source (ambientCG), at one resolution, with one set of four maps.
- v2 runs in Metal and in both Unity scenes, but its Unity shader is not tuned for speed, and the screenshots and most Unity numbers here are the first recipe. It has one seed per material in the Unity set. v3c runs in the Metal benchmark, the phone app and the Unity wall scene. v3, v3s and v3sc run in the Metal benchmark and the phone app. None of these three runs in Unity.
- Why the headline recipe loses to RTXNTC on the easy materials is not proven. The changes of v2 were chosen in runs on two development materials and then checked on the other six, and that is the evidence.
- Codec B (latents stored as ASTC so the hardware can filter them) only ties ASTC. It is kept as a negative result, with two other side results, at the end of `docs/astc-vs-ours.md`.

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
| `experiments/` | One script per experiment (`p0` to `p18`, with gaps) |
| `scripts/` | Reports, figures, plane renders, the cache simulation, shader drivers, the RTXNTC comparison |
| `phone/` | The Metal measurements as an iPhone app |
| `shader/` | Metal programs: decode timing, the mip chain with filtering, the texel cache prototype |
| `unity/` | The engine demo |
| `results/` | Run records, tables and figures |
| `tests/` | Checks on the metrics, the file format, the mip chain and the cache rules |

## Other projects

Other neural texture codecs, with what each one reports: [`docs/other-projects.md`](docs/other-projects.md). I ran only RTXNTC myself. What the others have and this repo does not: fast compression, BCn output, latents the hardware can filter, and a maintained SDK.

## Prior work

- Vaidyanathan et al., "Random-Access Neural Compression of Material Textures", SIGGRAPH 2023, and NVIDIA's RTXNTC SDK. The latent grids, the small MLP, one grid for two mip levels and stochastic filtering come from there. The SDK also describes inference on sample, on load and on feedback; the texel cache here is related to the third.
- Belcour, "Neural Texture Compression using Hypernetworks", arXiv 2606.26913, 2026. Several decoder sizes on the same latents is that paper's idea. This repo measures it.
- Shi et al., "Neural Block Compression: Variable Bitrates Feature Blocks for Texture Representation", AAAI 2025.

## License

The code and documents are under the MIT license (`LICENSE`). The textures and tools have their own terms; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
