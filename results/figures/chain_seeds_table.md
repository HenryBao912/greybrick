# The headline chain recipe over several seeds: decay 4 against decay 2, 2048, one 64,64 decoder, 4.57 chain bpp, full chain

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR. Seeds: 0, 1, 2.
Level 0 over ASTC = against the ASTC chain of equal memory. Ratio = ASTC's chain bpp at our level-0 quality / our chain bpp, per seed (it moves in steps of ASTC's block sizes).
View = the filtered ground-plane view (scripts/render_plane_trilinear.py), ours over the ASTC chain of equal memory.

## Decay 4

| material | level 0 dB, all seeds (runs) | mean | spread | mean over ASTC | memory ratio, all seeds | view over ASTC, all seeds | mean | levels 0 to 5 above ASTC, all seeds |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 34.19, 34.17, 34.18 (r1041, r1186, r1317) | 34.18 | 0.02 | +5.45 | 2.46x, 2.46x, 2.46x | +7.44, +7.35, +7.40 | +7.40 | 6, 6, 6 |
| acg_tiles101 | 40.57, 40.65, 40.74 (r1043, r1188, r1319) | 40.65 | 0.17 | +8.01 | 2.46x, 2.46x, 2.46x | +12.23, +12.69, +12.87 | +12.60 | 6, 6, 6 |
| acg_ground054 | 31.73, 31.72, 31.72 (r1044, r1189, r1320) | 31.72 | 0.01 | +4.50 | 2.67x, 2.67x, 2.67x | +5.02, +5.01, +5.02 | +5.02 | 6, 6, 6 |
| acg_woodfloor051 | 45.28, 45.26, 45.17 (r1045, r1190, r1321) | 45.24 | 0.10 | +1.94 | 1.68x, 1.57x, 1.57x | +4.49, +4.39, +4.34 | +4.41 | 6, 6, 6 |
| acg_fabric061 | 34.14, 34.23, 34.26 (r1046, r1191, r1322) | 34.21 | 0.11 | +6.21 | 3.13x, 3.13x, 3.13x | +8.09, +8.22, +8.22 | +8.18 | 5, 5, 5 |
| acg_rock035 | 31.08, 31.14, 31.15 (r1047, r1192, r1323) | 31.12 | 0.07 | +6.71 | 2.86x, 2.86x, 2.86x | +8.36, +8.37, +8.44 | +8.39 | 6, 6, 6 |
| acg_bark012 | 30.54, 30.54, 30.57 (r1048, r1201, r1324) | 30.55 | 0.03 | +4.09 | 2.35x, 2.35x, 2.35x | +5.98, +6.00, +5.98 | +5.99 | 6, 6, 6 |
| standin_bricks | 33.58, 33.51, 33.60 (r1042, r1187, r1318) | 33.56 | 0.09 | +1.54 | 1.54x, 1.54x, 1.54x | +4.45, +4.35, +4.53 | +4.45 | 6, 6, 6 |

Decay 4, seed means over 8 materials: level 0 over ASTC +1.54 to +8.01 dB, median +4.97; memory ratio 1.54x to 3.13x, median 2.46x; view over ASTC +4.41 to +12.60 dB, median +6.69. Largest seed spread on level 0: 0.17 dB. Levels below ASTC: 3 of 144.

## Decay 2

| material | level 0 dB, all seeds (runs) | mean | spread | mean over ASTC | memory ratio, all seeds | view over ASTC, all seeds | mean | levels 0 to 5 above ASTC, all seeds |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 33.94, 33.95, 33.96 (r1049, r1226, r1325) | 33.95 | 0.02 | +5.23 | 2.46x, 2.46x, 2.46x | +8.07, +8.04, +8.03 | +8.05 | 6, 6, 6 |
| acg_tiles101 | 39.93, 39.96, 39.98 (r1051, r1262, r1327) | 39.95 | 0.05 | +7.31 | 2.14x, 2.25x, 2.25x | +14.15, +14.25, +14.18 | +14.20 | 6, 6, 6 |
| acg_ground054 | 31.63, 31.60, 31.60 (r1052, r1293, r1328) | 31.61 | 0.03 | +4.38 | 2.46x, 2.46x, 2.46x | +5.42, +5.37, +5.44 | +5.41 | 6, 6, 6 |
| acg_woodfloor051 | 44.99, 44.80, 44.98 (r1053, r1294, r1329) | 44.92 | 0.19 | +1.62 | 1.54x, 1.43x, 1.54x | +5.07, +4.84, +5.08 | +5.00 | 6, 6, 6 |
| acg_fabric061 | 33.99, 33.88, 33.90 (r1054, r1295, r1354) | 33.93 | 0.11 | +5.93 | 2.92x, 2.92x, 2.92x | +8.83, +8.83, +8.84 | +8.83 | 6, 6, 6 |
| acg_rock035 | 30.88, 30.90, 30.94 (r1055, r1296, r1355) | 30.91 | 0.06 | +6.50 | 2.86x, 2.86x, 2.86x | +8.82, +8.81, +8.88 | +8.84 | 6, 6, 6 |
| acg_bark012 | 30.33, 30.35, 30.33 (r1056, r1297, r1356) | 30.33 | 0.02 | +3.88 | 2.21x, 2.35x, 2.21x | +6.37, +6.40, +6.37 | +6.38 | 6, 6, 6 |
| standin_bricks | 33.34, 33.31, 33.29 (r1050, r1243, r1326) | 33.31 | 0.05 | +1.29 | 1.43x, 1.43x, 1.43x | +5.29, +5.26, +5.25 | +5.27 | 6, 6, 6 |

Decay 2, seed means over 8 materials: level 0 over ASTC +1.29 to +7.31 dB, median +4.80; memory ratio 1.43x to 2.92x, median 2.36x; view over ASTC +5.00 to +14.20 dB, median +7.22. Largest seed spread on level 0: 0.19 dB. Levels below ASTC: 0 of 144.

## Decay 2 minus decay 4, seed means

| material | level 0 dB | filtered view dB | view seed spread: decay 4, decay 2 |
|---|---|---|---|
| hutong_wall | -0.23 | +0.65 | 0.09, 0.04 |
| acg_tiles101 | -0.70 | +1.60 | 0.63, 0.10 |
| acg_ground054 | -0.12 | +0.39 | 0.01, 0.07 |
| acg_woodfloor051 | -0.31 | +0.59 | 0.14, 0.24 |
| acg_fabric061 | -0.28 | +0.66 | 0.14, 0.02 |
| acg_rock035 | -0.21 | +0.45 | 0.07, 0.07 |
| acg_bark012 | -0.22 | +0.39 | 0.02, 0.03 |
| standin_bricks | -0.25 | +0.82 | 0.18, 0.04 |
