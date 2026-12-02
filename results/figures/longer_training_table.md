# The headline recipe, trained for twice the steps (P13.8): chain, decay 2, one 64,64 decoder, 2048, eight materials, seed 0

This recipe: 8 latent channels, 192000 steps, 4.565 bpp for the whole chain. Headline recipe (the base): 8 channels, 96000 steps, 4.565 bpp.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, full chain.
Rules as in `results/figures/headline_table.md`. One seed. This table changes no headline number.

| material | level 0 dB (run) | base level 0 dB (run) | change | levels 1 to 5 change, mean | seconds | level 0 over ASTC at equal chain memory: thorough, exhaustive | memory ratio at equal level-0 quality: thorough, exhaustive | the base's ratios | levels 0 to 5 above ASTC -exhaustive |
|---|---|---|---|---|---|---|---|---|---|
| hutong_wall | 34.04 (r1385) | 33.94 (r1049) | +0.10 | +0.11 | 591 | +5.31, +5.26 | 2.46x, 2.46x | 2.46x, 2.35x | 6 |
| acg_tiles101 | 40.38 (r1387) | 39.93 (r1051) | +0.46 | +0.49 | 546 | +7.74, +7.58 | 2.25x, 2.25x | 2.14x, 2.14x | 6 |
| acg_ground054 | 31.68 (r1388) | 31.63 (r1052) | +0.05 | +0.12 | 548 | +4.45, +4.38 | 2.46x, 2.46x | 2.46x, 2.46x | 6 |
| acg_woodfloor051 | 45.31 (r1389) | 44.99 (r1053) | +0.32 | +0.31 | 547 | +2.01, +1.61 | 1.68x, 1.54x | 1.54x, 1.22x | 6 |
| acg_fabric061 | 34.13 (r1390) | 33.99 (r1054) | +0.14 | +0.04 | 547 | +6.13, +5.98 | 3.13x, 2.92x | 2.92x, 2.92x | 6 |
| acg_rock035 | 31.01 (r1391) | 30.88 (r1055) | +0.13 | +0.11 | 547 | +6.60, +6.53 | 2.86x, 2.86x | 2.86x, 2.86x | 6 |
| acg_bark012 | 30.41 (r1392) | 30.33 (r1056) | +0.08 | +0.10 | 548 | +3.95, +3.89 | 2.35x, 2.35x | 2.21x, 2.21x | 6 |
| standin_bricks | 33.46 (r1386) | 33.34 (r1050) | +0.11 | +0.08 | 547 | +1.43, +1.33 | 1.54x, 1.43x | 1.43x, 1.43x | 6 |

Level 0 against the base: +0.05 to +0.46, median +0.12 dB.
Memory ratio against ASTC -thorough: 1.54x to 3.13x, median 2.40x. The base: 1.43x to 2.92x, median 2.34x.
Memory ratio against ASTC -exhaustive: 1.43x to 2.92x, median 2.40x. The base: 1.22x to 2.92x, median 2.28x.
Level 0 over ASTC -exhaustive at equal chain memory: +1.33 to +7.58, median +4.82 dB.
Levels above ASTC -exhaustive: 48 of 48.
Mean compression time: 553 s. The base: 281 s.
