# The filtered plane view from three cameras: our chain over the ASTC chain of equal memory, 2048, eight materials

One 64,64 decoder, 4.57 chain bpp, seed 0, trilinear filtering, all-channel PSNR against the same view of the reference.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. ASTC: -thorough.

| material | steep (60 degrees down): decay 4, decay 2 dB over ASTC | default (25 degrees): decay 4, decay 2 | grazing (10 degrees): decay 4, decay 2 |
|---|---|---|---|
| hutong_wall | +6.23 (r1260), +6.20 (r1269) | +7.44 (r1061), +8.07 (r1069) | +7.66 (r1277), +9.20 (r1285) |
| acg_tiles101 | +9.37 (r1261), +9.04 (r1270) | +12.23 (r1062), +14.15 (r1070) | +13.05 (r1278), +17.14 (r1286) |
| acg_ground054 | +4.09 (r1263), +4.19 (r1271) | +5.02 (r1063), +5.42 (r1071) | +8.21 (r1279), +9.19 (r1287) |
| acg_woodfloor051 | +2.09 (r1264), +1.98 (r1272) | +4.49 (r1064), +5.07 (r1072) | +7.10 (r1280), +8.90 (r1288) |
| acg_fabric061 | +6.45 (r1265), +6.55 (r1273) | +8.09 (r1065), +8.83 (r1073) | +10.59 (r1281), +12.81 (r1289) |
| acg_rock035 | +7.02 (r1266), +7.09 (r1274) | +8.36 (r1066), +8.82 (r1074) | +9.52 (r1282), +10.29 (r1290) |
| acg_bark012 | +4.77 (r1267), +4.77 (r1275) | +5.98 (r1067), +6.37 (r1075) | +6.96 (r1283), +7.86 (r1291) |
| standin_bricks | +1.74 (r1268), +1.66 (r1276) | +4.45 (r1068), +5.29 (r1076) | +6.46 (r1284), +8.72 (r1292) |

steep camera: decay 4 over ASTC +1.74 to +9.37 dB, median +5.50; decay 2 over ASTC +1.66 to +9.04 dB, median +5.48; decay 2 minus decay 4: -0.33 to +0.10 dB, median -0.02. Lower filter level of the plane pixels, levels 0 to 5: 87%, 13%, 0%, 0%, 0%, 0%.
default camera: decay 4 over ASTC +4.45 to +12.23 dB, median +6.71; decay 2 over ASTC +5.07 to +14.15 dB, median +7.22; decay 2 minus decay 4: +0.39 to +1.92 dB, median +0.61.
grazing camera: decay 4 over ASTC +6.46 to +13.05 dB, median +7.94; decay 2 over ASTC +7.86 to +17.14 dB, median +9.19; decay 2 minus decay 4: +0.78 to +4.09 dB, median +1.67. Lower filter level of the plane pixels, levels 0 to 5: 0%, 8%, 27%, 19%, 14%, 10%.
