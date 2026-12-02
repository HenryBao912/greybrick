# The headline recipe, at 12 latent channels (P14.2): chain, decay 2, one 64,64 decoder, 2048, eight materials, seed 0

This recipe: 12 latent channels, 96000 steps, 6.836 bpp for the whole chain. Headline recipe (the base): 8 channels, 96000 steps, 4.565 bpp.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, full chain.
Rules as in `results/figures/headline_table.md`. One seed. This table changes no headline number.

| material | level 0 dB (run) | base level 0 dB (run) | change | levels 1 to 5 change, mean | seconds | level 0 over ASTC at equal chain memory: thorough, exhaustive | memory ratio at equal level-0 quality: thorough, exhaustive | the base's ratios | levels 0 to 5 above ASTC -exhaustive |
|---|---|---|---|---|---|---|---|---|---|
| hutong_wall | 36.02 (r1409) | 33.94 (r1049) | +2.08 | +2.69 | 319 | +5.80, +5.74 | 2.20x, 2.20x | 2.46x, 2.35x | 6 |
| acg_tiles101 | 41.70 (r1411) | 39.93 (r1051) | +1.78 | +2.19 | 325 | +6.67, +6.47 | 2.09x, 1.95x | 2.14x, 2.14x | 6 |
| acg_ground054 | 34.05 (r1412) | 31.63 (r1052) | +2.42 | +2.60 | 329 | +5.65, +5.56 | 2.43x, 2.43x | 2.46x, 2.46x | 6 |
| acg_woodfloor051 | 46.45 (r1413) | 44.99 (r1053) | +1.46 | +1.42 | 327 | +1.52, +1.19 | 1.26x, 1.12x | 1.54x, 1.22x | 6 |
| acg_fabric061 | 36.11 (r1414) | 33.99 (r1054) | +2.11 | +2.06 | 328 | +5.86, +5.71 | 2.65x, 2.65x | 2.92x, 2.92x | 6 |
| acg_rock035 | 33.09 (r1415) | 30.88 (r1055) | +2.21 | +2.87 | 323 | +7.27, +7.19 | 1.99x, 1.91x | 2.86x, 2.86x | 6 |
| acg_bark012 | 32.57 (r1416) | 30.33 (r1056) | +2.25 | +2.39 | 327 | +4.45, +4.38 | 2.09x, 1.95x | 2.21x, 2.21x | 6 |
| standin_bricks | 35.34 (r1410) | 33.34 (r1050) | +1.99 | +2.05 | 325 | +1.94, +1.83 | 1.57x, 1.57x | 1.43x, 1.43x | 6 |

The base is a different bitrate, so the two change columns show what the extra or missing bits do, not a like-for-like comparison.
Memory ratio against ASTC -thorough: 1.26x to 2.65x, median 2.09x. The base: 1.43x to 2.92x, median 2.34x.
Memory ratio against ASTC -exhaustive: 1.12x to 2.65x, median 1.95x. The base: 1.22x to 2.92x, median 2.28x.
Level 0 over ASTC -exhaustive at equal chain memory: +1.19 to +7.19, median +5.64 dB.
Levels above ASTC -exhaustive: 48 of 48.
Mean compression time: 325 s. The base: 281 s.
