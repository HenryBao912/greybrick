# The headline recipe, at 5 latent channels (P14.2): chain, decay 2, one 64,64 decoder, 2048, eight materials, seed 0

This recipe: 5 latent channels, 96000 steps, 2.862 bpp for the whole chain. Headline recipe (the base): 8 channels, 96000 steps, 4.565 bpp.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, full chain.
Rules as in `results/figures/headline_table.md`. One seed. This table changes no headline number.
ASTC has no setting this small. "Equal chain memory" here is ASTC's smallest mix (12x12 blocks everywhere), which has 25% more bits than our chain.

| material | level 0 dB (run) | base level 0 dB (run) | change | levels 1 to 5 change, mean | seconds | level 0 over ASTC at equal chain memory: thorough, exhaustive | memory ratio at equal level-0 quality: thorough, exhaustive | the base's ratios | levels 0 to 5 above ASTC -exhaustive |
|---|---|---|---|---|---|---|---|---|---|
| hutong_wall | 31.67 (r1401) | 33.94 (r1049) | -2.27 | -2.69 | 251 | +3.98, +3.93 | 2.50x, 2.50x | 2.46x, 2.35x | 6 |
| acg_tiles101 | 37.53 (r1403) | 39.93 (r1051) | -2.40 | -2.64 | 276 | +6.91, +6.76 | 2.50x, 2.50x | 2.14x, 2.14x | 6 |
| acg_ground054 | 29.06 (r1404) | 31.63 (r1052) | -2.57 | -2.39 | 253 | +2.54, +2.49 | 2.68x, 2.50x | 2.46x, 2.46x | 6 |
| acg_woodfloor051 | 42.78 (r1405) | 44.99 (r1053) | -2.21 | -2.11 | 258 | +0.75, +0.27 | 1.43x, 1.43x | 1.54x, 1.22x | 6 |
| acg_fabric061 | 31.51 (r1406) | 33.99 (r1054) | -2.49 | -2.09 | 260 | +4.68, +4.54 | 3.01x, 3.01x | 2.92x, 2.92x | 6 |
| acg_rock035 | 28.11 (r1407) | 30.88 (r1055) | -2.77 | -2.95 | 256 | +4.63, +4.57 | 3.01x, 2.68x | 2.86x, 2.86x | 6 |
| acg_bark012 | 27.87 (r1408) | 30.33 (r1056) | -2.46 | -2.51 | 257 | +2.53, +2.47 | 2.28x, 2.28x | 2.21x, 2.21x | 6 |
| standin_bricks | 30.98 (r1402) | 33.34 (r1050) | -2.36 | -2.34 | 250 | -0.11, -0.21 | 1.25x, 1.25x | 1.43x, 1.43x | 5 |

The base is a different bitrate, so the two change columns show what the extra or missing bits do, not a like-for-like comparison.
Memory ratio against ASTC -thorough: 1.25x to 3.01x, median 2.50x. The base: 1.43x to 2.92x, median 2.34x.
Memory ratio against ASTC -exhaustive: 1.25x to 3.01x, median 2.50x. The base: 1.22x to 2.92x, median 2.28x.
Level 0 over ASTC -exhaustive at equal chain memory: -0.21 to +6.76, median +3.21 dB.
Levels above ASTC -exhaustive: 47 of 48.
Mean compression time: 258 s. The base: 281 s.
