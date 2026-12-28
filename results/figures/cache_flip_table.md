# The texel cache stored as ASTC: GPU memory of v3c against ASTC with a mean FLIP error that is not higher (P45)

Eight development materials, one seed, level 0 scored, whole chains counted, sizes computed. The rule and the checks:
`experiments/p45_cache_flip.py`. Records: `results/flip_cache/`. The cache without the second compression: `astc_flip_table.md`.

**The word of the rule: GO, from 30 materials on (the gate is 32).** With every allocation of the Unity code counted it is **31**. A development result, computed, not measured.

- ASTC takes 3.81 MB at the mean. v3c takes 2.59 MB for each material and 36.66 MB for a cache of 2512 tiles.
- The saving at 32 materials is 2.0%, at 64 materials 17.0%.
- 0.00058 more allowed FLIP error for ASTC turns the word into STOP.
- 2,512 tiles is the need of a view of eight walls. What 32 materials need is not measured. At 32 materials the saving is gone above 2,680 tiles, and one texture holds 2,656.
- The caches of 4,586 tiles, and more than 52 materials with 2,512 tiles, need more slots in a row than the texture has now.
- Only level 0 is matched. At levels 1 to 5 the same ASTC mixes have the higher error in 39 of 40 pairs.
- With the cache without the second compression (P44) the number is 58, and that word is STOP: `astc_flip_table.md`.

| cache and measure | ASTC, mean | median | break-even, 628 tiles | break-even, 1256 tiles | break-even, 2512 tiles | break-even, 4586 tiles | 2,512 tiles, the formula of the rule | 2,512 tiles, without one material |
|---|---|---|---|---|---|---|---|---|
| the encoder in Unity, FLIP (the rule) | 3.81 MB | 3.71 MB | 9 | 16 | 31 | 54 | 30 | 24 to 46 |
| the same, 0.001 more error | 3.64 MB | 3.71 MB | 11 | 19 | 35 | 63 | 35 | 27 to 51 |
| the same, an exposure for each case | 3.95 MB | 3.72 MB | 8 | 15 | 28 | 49 | 28 | 23 to 39 |
| the same, ASTC by the PSNR of the maps | 4.74 MB | 4.82 MB | 5 | 9 | 18 | 31 | 18 | 16 to 20 |
| astcenc -thorough in the cache, FLIP | 3.90 MB | 3.72 MB | 9 | 15 | 28 | 50 | 28 | 22 to 41 |
| the same, an exposure for each case (-thorough) | 4.10 MB | 3.72 MB | 8 | 13 | 25 | 44 | 25 | 22 to 33 |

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
