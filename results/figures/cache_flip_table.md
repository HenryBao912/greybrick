# The texel cache stored as ASTC: GPU memory of v3c against ASTC with the same lit picture (P45)

Eight development materials, one seed, level 0 scored, whole chains counted, sizes computed. The rule and the checks:
`experiments/p45_cache_flip.py`. Records: `results/flip_cache/`. The cache without the second compression: `astc_flip_table.md`.

**The word of the rule: GO.** ASTC with the lit picture of the cache takes 3.81 MB at the mean. v3c takes 2.59 MB for each material and 36.66 MB for a cache of 2512 tiles.
ASTC needs more memory from 30 materials on. The gate is 32. With one more feedback picture, for more than eight materials: 31.

| cache and measure | ASTC, mean | median | break-even, 628 tiles | break-even, 1256 tiles | break-even, 2512 tiles | break-even, 4586 tiles | without one material |
|---|---|---|---|---|---|---|---|
| the encoder in Unity, FLIP (the rule) | 3.81 MB | 3.71 MB | 9 | 16 | 30 | 54 | 24 to 46 |
| the same, 0.001 more error | 3.64 MB | 3.71 MB | 11 | 19 | 35 | 63 | 27 to 51 |
| the same, an exposure for each case | 3.95 MB | 3.72 MB | 8 | 15 | 28 | 49 | 23 to 39 |
| the same, ASTC by the PSNR of the maps | 4.74 MB | 4.82 MB | 5 | 9 | 18 | 31 | 15 to 20 |
| astcenc -thorough in the cache, FLIP | 3.90 MB | 3.72 MB | 9 | 15 | 28 | 50 | 22 to 41 |
| the same, an exposure for each case (-thorough) | 4.10 MB | 3.72 MB | 7 | 13 | 25 | 44 | 22 to 33 |

| material | PSNR: file / Unity's encoder / -thorough | FLIP: file / Unity's encoder / -thorough | ASTC for the file (P44) | for Unity's encoder | its mix | for -thorough |
|---|---|---|---|---|---|---|
| Hutong wall | 34.92 / 33.34 / 34.17 dB | 0.0740 / 0.0791 / 0.0762 | 4.52 MB | 4.02 MB | three textures, AO and roughness as L+A: 10x10 6x6 12x12 | 4.02 MB |
| Tiles101 | 42.79 / 38.48 / 41.95 dB | 0.0394 / 0.0429 / 0.0393 | 1.25 MB | 1.25 MB | color+AO, normal XY+roughness: 12x12 12x12 | 1.25 MB |
| Ground054 | 32.11 / 31.35 / 31.66 dB | 0.0948 / 0.1008 / 0.0985 | 5.61 MB | 4.99 MB | color, normal XY+roughness+AO: 8x8 5x5 | 5.12 MB |
| Woodfloor051 | 46.83 / 44.67 / 46.35 dB | 0.0270 / 0.0314 / 0.0276 | 2.70 MB | 1.88 MB | three textures, AO and roughness as L+A: 12x12 12x12 12x12 | 2.43 MB |
| Fabric061 | 35.21 / 33.48 / 34.64 dB | 0.0549 / 0.0635 / 0.0592 | 7.81 MB | 6.71 MB | three textures, AO and roughness as L+A: 6x6 5x5 12x12 | 6.71 MB |
| Rock035 | 32.09 / 29.96 / 30.72 dB | 0.0997 / 0.1098 / 0.1064 | 5.39 MB | 4.84 MB | three textures, AO and roughness as L+A: 12x12 5x5 12x12 | 4.84 MB |
| Bark012 | 31.30 / 29.97 / 30.88 dB | 0.1244 / 0.1296 / 0.1261 | 3.42 MB | 3.40 MB | color, normal XY+roughness+AO: 10x10 6x6 | 3.42 MB |
| Bricks059 | 35.41 / 34.38 / 35.05 dB | 0.0569 / 0.0592 / 0.0577 | 3.42 MB | 3.40 MB | color+AO, normal XY+roughness: 10x10 6x6 | 3.42 MB |
