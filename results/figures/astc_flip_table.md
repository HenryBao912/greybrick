# ASTC against v3c by FLIP of the lit picture: GPU memory and the break-even of the texel cache (P44, stage 0)

Eight development materials, one seed, level 0 scored, whole chains counted. ASTC: 540 mixes for each material, `-exhaustive`.
The rule, the picture and the checks: `experiments/p44_astc_flip.py`. Records: `results/flip_astc/`.

**The word of the rule: STOP.** ASTC with the same lit picture takes 4.27 MB at the mean, v3c takes 2.74 MB for each material and 87.73 MB for a cache of 2512 tiles.
ASTC needs more memory from 58 materials on. The gate is 32.
The cache size carries this number: at 32 materials v3c needs less memory only with a cache of at most 1400 tiles.

Score = the mean FLIP error of five light cases on level 0. The sizes count all 12 levels. The cache mode is computed, not measured.

| ASTC chosen by | mean size | median size | break-even, 628 tiles | break-even, 1256 tiles | break-even, 2512 tiles | break-even, 4586 tiles | ASTC / v3c, 30 materials, 2512 tiles | ASTC / v3c, 32 materials, 2512 tiles | ASTC / v3c, 64 materials, 2512 tiles | break-even without one material |
|---|---|---|---|---|---|---|---|---|---|---|
| PSNR of the maps | 6.30 MB | 6.39 MB | 7 | 13 | 25 | 45 | 1.11x | 1.15x | 1.53x | 23 to 27 |
| FLIP, the rule | 4.27 MB | 3.97 MB | 15 | 29 | 58 | 105 | 0.75x | 0.78x | 1.04x | 45 to 86 |
| FLIP, 0.001 more error | 4.10 MB | 3.97 MB | 17 | 33 | 65 | 118 | 0.72x | 0.75x | 1.00x | 50 to 93 |
| FLIP, an exposure for each case | 4.47 MB | 3.97 MB | 13 | 26 | 51 | 93 | 0.79x | 0.82x | 1.09x | 45 to 70 |

| material | v3c PSNR | ASTC by PSNR | ASTC by FLIP | / v3c file | its mix | its PSNR | Basis rival of P39 on the GPU | FLIP: v3c / best ASTC at equal memory | ASTC by FLIP, exposure for each case | FLIP there: v3c / best ASTC at equal memory |
|---|---|---|---|---|---|---|---|---|---|---|
| Hutong wall | 34.92 dB | 6.39 MB | 4.52 MB | 1.85x | three textures, AO and roughness as L+A: 8x8 6x6 12x12 | 32.54 dB | 4.02 MB | 0.0740 / 0.1066 | 4.52 MB | 0.0779 / 0.1122 |
| Tiles101 | 42.79 dB | 7.89 MB | 1.25 MB | 0.51x | color+AO, normal XY+roughness: 12x12 12x12 | 30.13 dB | 1.25 MB | 0.0394 / 0.0227 | 2.65 MB | 0.0636 / 0.0659 |
| Ground054 | 32.11 dB | 6.09 MB | 5.61 MB | 2.29x | three textures, AO and roughness as L+A: 8x8 5x5 12x12 | 31.64 dB | 6.22 MB | 0.0948 / 0.1404 | 5.61 MB | 0.1004 / 0.1489 |
| Woodfloor051 | 46.83 dB | 4.02 MB | 2.70 MB | 1.10x | three textures, AO and roughness as L+A: 10x10 10x10 10x10 | 43.92 dB | 3.20 MB | 0.0270 / 0.0276 | 2.92 MB | 0.0532 / 0.0577 |
| Fabric061 | 35.21 dB | 7.49 MB | 7.81 MB | 3.19x | three textures, AO and roughness as L+A: 5x5 5x5 12x12 | 34.06 dB | 7.81 MB | 0.0549 / 0.1189 | 7.81 MB | 0.0593 / 0.1291 |
| Rock035 | 32.09 dB | 6.49 MB | 5.39 MB | 2.20x | three textures, AO and roughness as L+A: 10x10 5x5 10x10 | 30.37 dB | 6.22 MB | 0.0997 / 0.1752 | 5.39 MB | 0.1121 / 0.1954 |
| Bark012 | 31.30 dB | 6.39 MB | 3.42 MB | 1.40x | three textures, AO and roughness as L+A: 8x8 8x8 12x12 | 28.26 dB | 3.90 MB | 0.1244 / 0.1492 | 3.42 MB | 0.1352 / 0.1611 |
| Bricks059 | 35.41 dB | 5.61 MB | 3.42 MB | 1.40x | three textures, AO and roughness as L+A: 8x8 8x8 12x12 | 33.57 dB | 3.90 MB | 0.0569 / 0.0684 | 3.42 MB | 0.0721 / 0.0861 |
