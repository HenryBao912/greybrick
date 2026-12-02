# The chain recipe at two sampling settings, 2048, one 64,64 decoder, 4.57 chain bpp, full chain

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, one seed.
Decay 4 = every texel of the chain sampled equally often (the recipe of the headline table). Decay 2 = far levels sampled more.
View = a ground plane in perspective with trilinear filtering (scripts/render_plane_trilinear.py), one camera, against the ASTC chain of equal memory.

| material | level 0 dB: decay 4, decay 2 | level 0 over ASTC at equal chain memory: 4, 2 | memory ratio at equal level-0 quality: 4, 2 | smallest gain over ASTC on levels 0 to 5: 4, 2 | filtered view dB: 4, 2, ASTC | view over ASTC: 4, 2 |
|---|---|---|---|---|---|---|
| hutong_wall | 34.19 (r1041), 33.94 (r1049) | +5.46, +5.22 | 2.46x, 2.46x | +5.31, +5.22 | 41.53 (r1061), 42.16 (r1069), 34.09 | +7.44, +8.07 |
| acg_tiles101 | 40.57 (r1043), 39.93 (r1051) | +7.93, +7.28 | 2.46x, 2.14x | +7.93, +7.28 | 45.13 (r1062), 47.05 (r1070), 32.90 | +12.23, +14.15 |
| acg_ground054 | 31.73 (r1044), 31.63 (r1052) | +4.50, +4.40 | 2.67x, 2.46x | +4.50, +4.40 | 40.70 (r1063), 41.10 (r1071), 35.68 | +5.02, +5.42 |
| acg_woodfloor051 | 45.28 (r1045), 44.99 (r1053) | +1.98, +1.69 | 1.68x, 1.54x | +1.98, +1.69 | 51.45 (r1064), 52.03 (r1072), 46.96 | +4.49, +5.07 |
| acg_fabric061 | 34.14 (r1046), 33.99 (r1054) | +6.15, +5.99 | 3.13x, 2.92x | -0.94, +3.01 | 42.20 (r1065), 42.94 (r1073), 34.12 | +8.09, +8.83 |
| acg_rock035 | 31.08 (r1047), 30.88 (r1055) | +6.67, +6.47 | 2.86x, 2.86x | +6.67, +6.47 | 37.97 (r1066), 38.43 (r1074), 29.61 | +8.36, +8.82 |
| acg_bark012 | 30.54 (r1048), 30.33 (r1056) | +4.08, +3.87 | 2.35x, 2.21x | +3.63, +3.87 | 36.96 (r1067), 37.35 (r1075), 30.98 | +5.98, +6.37 |
| standin_bricks | 33.58 (r1042), 33.34 (r1050) | +1.55, +1.32 | 1.54x, 1.43x | +1.55, +1.32 | 38.69 (r1068), 39.53 (r1076), 34.24 | +4.45, +5.29 |

Decay 4: level 0 over ASTC +1.55 to +7.93 dB, median +4.98; memory ratio 1.54x to 3.13x, median 2.46x (8 of 8 materials have the ASTC chain); filtered view over ASTC +4.45 to +12.23 dB, median +6.71.

Decay 2: level 0 over ASTC +1.32 to +7.28 dB, median +4.81; memory ratio 1.43x to 2.92x, median 2.34x (8 of 8 materials have the ASTC chain); filtered view over ASTC +5.07 to +14.15 dB, median +7.22.
