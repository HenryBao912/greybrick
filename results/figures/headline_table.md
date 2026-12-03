# Headline table: codec A with a full mip chain (decay 2) against ASTC with a full mip chain, 2048, eight materials

Ours: one 64,64 decoder, 8 latent channels, 4.57 bpp for the whole chain, seeds 0, 1, 2. Chain bpp = all bits of all levels / texels of level 0.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files, normals renormalized at load. All-channel PSNR, full chain.
ASTC is given three times: encoded with astcenc -thorough (measured rows), with -exhaustive (all 216 block-size mixes of the three-texture layout, P13.5), and with -exhaustive over the five texture layouts of P18 (`results/figures/astc_layouts_table.md`).
View = a ground plane in perspective with trilinear filtering, one camera, ASTC -thorough (scripts/render_plane_trilinear.py).

| material | our level 0 dB, mean of 3 seeds (runs) | level 0 over ASTC at equal chain memory: thorough, exhaustive | memory ratio at equal level-0 quality, per seed: thorough | the same: exhaustive | levels 0 to 5 above ASTC, per seed: thorough; exhaustive | filtered view over ASTC |
|---|---|---|---|---|---|---|
| hutong_wall | 33.95 (r1049, r1226, r1325) | +5.23, +5.17 | 2.46x, 2.46x, 2.46x | 2.35x, 2.35x, 2.46x | 6, 6, 6; 6, 6, 6 | +8.05 |
| acg_tiles101 | 39.95 (r1051, r1262, r1327) | +7.31, +7.15 | 2.14x, 2.25x, 2.25x | 2.14x, 2.14x, 2.14x | 6, 6, 6; 6, 6, 6 | +14.20 |
| acg_ground054 | 31.61 (r1052, r1293, r1328) | +4.38, +4.31 | 2.46x, 2.46x, 2.46x | 2.46x, 2.46x, 2.46x | 6, 6, 6; 6, 6, 6 | +5.41 |
| acg_woodfloor051 | 44.92 (r1053, r1294, r1329) | +1.62, +1.22 | 1.54x, 1.43x, 1.54x | 1.22x, 1.22x, 1.22x | 6, 6, 6; 6, 6, 6 | +5.00 |
| acg_fabric061 | 33.93 (r1054, r1295, r1354) | +5.93, +5.78 | 2.92x, 2.92x, 2.92x | 2.92x, 2.67x, 2.92x | 6, 6, 6; 6, 6, 6 | +8.83 |
| acg_rock035 | 30.91 (r1055, r1296, r1355) | +6.50, +6.43 | 2.86x, 2.86x, 2.86x | 2.86x, 2.86x, 2.86x | 6, 6, 6; 6, 6, 6 | +8.84 |
| acg_bark012 | 30.33 (r1056, r1297, r1356) | +3.88, +3.81 | 2.21x, 2.35x, 2.21x | 2.21x, 2.21x, 2.21x | 6, 6, 6; 6, 6, 6 | +6.38 |
| standin_bricks | 33.31 (r1050, r1243, r1326) | +1.29, +1.19 | 1.43x, 1.43x, 1.43x | 1.43x, 1.43x, 1.43x | 6, 6, 6; 6, 6, 6 | +5.27 |

## Against the best ASTC layout (-exhaustive, five layouts)

| material | level 0 over ASTC at equal chain memory | memory ratio at equal level-0 quality, per seed | ASTC's cheapest mix that reaches our quality (seed 0) | it is above ours by | the ratio on a line | levels 0 to 5 above ASTC, per seed |
|---|---|---|---|---|---|---|
| hutong_wall | +4.58 | 2.25x, 2.25x, 2.25x | three textures, AO and roughness as L+A: 10x10 5x5 10x10 | +0.05 dB | 2.24x | 6, 6, 6 |
| acg_tiles101 | +5.87 | 2.14x, 2.14x, 2.14x | three textures: 5x5 10x10 12x12 | +0.23 dB | 2.05x | 6, 6, 6 |
| acg_ground054 | +3.83 | 2.35x, 2.35x, 2.35x | three textures, AO and roughness as L+A: 8x8 5x5 12x12 | +0.03 dB | 2.32x | 6, 6, 6 |
| acg_woodfloor051 | +1.11 | 1.22x, 1.11x, 1.22x | three textures: 8x8 12x12 10x10 | +0.04 dB | 1.13x | 6, 6, 6 |
| acg_fabric061 | +5.34 | 2.67x, 2.67x, 2.67x | three textures, AO and roughness as L+A: 8x8 5x5 8x8 | +0.06 dB | 2.63x | 6, 6, 6 |
| acg_rock035 | +5.61 | 2.60x, 2.60x, 2.60x | color+AO, normal XY+roughness: 12x12 4x4 | +1.05 dB | 2.49x | 6, 6, 6 |
| acg_bark012 | +3.77 | 2.21x, 2.21x, 2.21x | three textures: 8x8 6x6 8x8 | +0.06 dB | 2.11x | 6, 6, 6 |
| standin_bricks | +1.14 | 1.43x, 1.43x, 1.43x | three textures: 8x8 8x8 12x12 | +0.19 dB | 1.38x | 6, 6, 6 |

## Summary (seed means, then the range and the median over the eight materials)

| | against ASTC -thorough | against ASTC -exhaustive |
|---|---|---|
| memory ratio at equal level-0 quality | 1.43x to 2.92x, median 2.36x | 1.22x to 2.86x, median 2.30x |
| level 0 at equal chain memory | +1.29 to +7.31 dB, median +4.80 | +1.19 to +7.15 dB, median +4.74 |
| levels 0 to 5 above ASTC, all seeds | 144 of 144 | 144 of 144 |
| filtered view | +5.00 to +14.20 dB, median +7.22 | not rendered |

Against the best ASTC layout (-exhaustive, five layouts), seed means over the 8 materials:
- memory ratio at equal level-0 quality: 1.18x to 2.67x, median 2.23x, mean 2.10x
- the same on a line between ASTC mixes: 1.13x to 2.63x, median 2.17x, mean 2.05x
- level 0 at equal chain memory: +1.11 to +5.87 dB, median +4.20, mean +3.91
- levels 0 to 5 above ASTC, all seeds: 144 of 144
- hutong wall: ASTC needs 10.28 bpp for our level-0 quality

Hutong wall: our chain is 4.57 bpp; ASTC needs 11.23 bpp (-thorough) or 10.88 bpp (-exhaustive) for the same level-0 quality (seed means).
Largest seed spread of our level 0: 0.19 dB.
The earlier recipe (decay 4) is in `results/figures/mip_table.md`; both recipes side by side over seeds in `results/figures/chain_seeds_table.md`.
