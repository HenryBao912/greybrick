# The tool's default file over two seeds: full mip chain, 64,64 and 32,32 decoders, decay 2, 2048, eight materials

Seed 0 from `compress.py --mips --two-decoders` (P12.8), seed 1 from `experiments/p11_6_chain.py` (P14.1). 4.577 chain bpp.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR, full chain.
View = a ground plane in perspective with trilinear filtering, one camera, against ASTC -thorough at equal chain memory.
Each cell: seed 0, seed 1.

| material | runs | level 0, big decoder | level 0, 32,32 decoder | view over ASTC: big | view over ASTC: mixed | view over ASTC: 32,32 everywhere | mixed below big in the view |
|---|---|---|---|---|---|---|---|
| hutong_wall | r1091, view r1150, r1393, view r1417 | 33.95, 33.91 | 33.24, 33.29 | +7.97, +7.96 | +7.05, +7.21 | +6.86, +7.02 | 0.92, 0.75 |
| acg_tiles101 | r1093, view r1152, r1395, view r1419 | 39.83, 39.71 | 37.59, 37.77 | +13.80, +13.84 | +11.63, +11.75 | +11.17, +11.37 | 2.17, 2.08 |
| acg_ground054 | r1094, view r1153, r1396, view r1420 | 31.61, 31.57 | 31.36, 31.34 | +5.40, +5.37 | +5.10, +5.10 | +5.00, +5.01 | 0.30, 0.26 |
| acg_woodfloor051 | r1095, view r1155, r1397, view r1421 | 44.98, 44.89 | 44.31, 44.08 | +4.98, +4.96 | +4.22, +4.22 | +4.00, +3.97 | 0.76, 0.73 |
| acg_fabric061 | r1108, view r1156, r1398, view r1422 | 33.87, 33.87 | 32.82, 32.79 | +8.66, +8.65 | +7.71, +7.65 | +7.26, +7.20 | 0.95, 1.00 |
| acg_rock035 | r1126, view r1158, r1399, view r1423 | 30.89, 30.85 | 30.38, 30.22 | +8.80, +8.79 | +8.16, +8.11 | +7.96, +7.92 | 0.64, 0.68 |
| acg_bark012 | r1148, view r1160, r1400, view r1424 | 30.27, 30.31 | 29.71, 29.89 | +6.32, +6.33 | +5.70, +5.86 | +5.52, +5.71 | 0.63, 0.47 |
| standin_bricks | r1092, view r1162, r1394, view r1418 | 33.32, 33.26 | 32.40, 32.51 | +5.20, +5.14 | +3.95, +3.96 | +3.66, +3.71 | 1.25, 1.18 |

Largest difference between the seeds on level 0: big decoder 0.12 dB, 32,32 decoder 0.22 dB.
Seed 0: 32,32 everywhere over ASTC in the view +3.66 to +11.17 dB, median +6.19; mixed below big 0.30 to 2.17 dB, median 0.84.
Seed 1: 32,32 everywhere over ASTC in the view +3.71 to +11.37 dB, median +6.36; mixed below big 0.26 to 2.08 dB, median 0.74.
