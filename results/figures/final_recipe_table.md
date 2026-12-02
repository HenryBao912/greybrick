# The default recipe on eight materials: full mip chain, two decoders (64,64 and 32,32), decay 2, 2048

From `compress.py --mips --two-decoders`: the numbers are decoded from the files on disk. All-channel PSNR, one seed.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.
View = a ground plane in perspective with trilinear filtering, one camera (scripts/render_plane_trilinear.py).

| material | chain bpp (run) | level 0: big, cheap, ASTC at equal chain memory (run) | levels 0 to 5 above ASTC: big, cheap | big on level 0 against the one-decoder chain (P12.6) | filtered view dB: big, mixed, cheap, ASTC (run) | view over ASTC: big, mixed, cheap |
|---|---|---|---|---|---|---|
| hutong_wall | 4.577 (r1091) | 33.95, 33.24, 28.73 (r0792) | 6 of 6, 6 of 6 | +0.00 | 42.06, 41.14, 40.95, 34.09 (r1150) | +7.97, +7.05, +6.86 |
| acg_tiles101 | 4.577 (r1093) | 39.83, 37.59, 32.64 (r0804) | 6 of 6, 6 of 6 | -0.09 | 46.70, 44.53, 44.07, 32.90 (r1152) | +13.80, +11.63, +11.17 |
| acg_ground054 | 4.577 (r1094) | 31.61, 31.36, 27.23 (r0801) | 6 of 6, 6 of 6 | -0.02 | 41.07, 40.78, 40.68, 35.68 (r1153) | +5.40, +5.10, +5.00 |
| acg_woodfloor051 | 4.577 (r1095) | 44.98, 44.31, 43.30 (r0795) | 6 of 6, 6 of 6 | -0.01 | 51.94, 51.18, 50.96, 46.96 (r1155) | +4.98, +4.22, +4.00 |
| acg_fabric061 | 4.577 (r1108) | 33.87, 32.82, 28.00 (r0810) | 6 of 6, 5 of 6 | -0.12 | 42.77, 41.82, 41.37, 34.12 (r1156) | +8.66, +7.71, +7.26 |
| acg_rock035 | 4.577 (r1126) | 30.89, 30.38, 24.41 (r0798) | 6 of 6, 6 of 6 | +0.01 | 38.41, 37.77, 37.57, 29.61 (r1158) | +8.80, +8.16, +7.96 |
| acg_bark012 | 4.577 (r1148) | 30.27, 29.71, 26.46 (r0807) | 6 of 6, 6 of 6 | -0.05 | 37.31, 36.68, 36.50, 30.98 (r1160) | +6.32, +5.70, +5.52 |
| standin_bricks | 4.577 (r1092) | 33.32, 32.40, 32.03 (r0793) | 6 of 6, 6 of 6 | -0.03 | 39.44, 38.19, 37.90, 34.24 (r1162) | +5.20, +3.95, +3.66 |

Filtered view over ASTC, big: +4.98 to +13.80 dB, median +7.15. Multiply-adds per pixel in this view (up to 8 decodes): 58334.

Filtered view over ASTC, mixed: +3.95 to +11.63 dB, median +6.38. Multiply-adds per pixel in this view (up to 8 decodes): 26440.

Filtered view over ASTC, cheap: +3.66 to +11.17 dB, median +6.19. Multiply-adds per pixel in this view (up to 8 decodes): 21121.

Mixed below big in the view: 0.30 to 2.17 dB, median 0.84. Files equal to the computed size: 8 of 8.
