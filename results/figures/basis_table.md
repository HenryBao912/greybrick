# Download size: codec A against Basis Universal (XUASTC LDR) on the second held-out set

Materials: the 30 picks of `textures/holdout2/selection.json`. Codec A: the records of the clean test of P29 (v3 and v3s with three seeds, v2 with one). Basis Universal 2.50.0, XUASTC LDR, arithmetic profile, effort 6; for each material the best mix of five layouts, six block sizes and three qualities per texture (no lossy step, -quality 75, -quality 50). Sizes are bits of the whole mip chain per texel of level 0. Quality is the all-channel PSNR of level 0. The rule: the docstring of `scripts/basis_report.py`, fixed before the first Basis run on these materials.

## v3 (4.692 chain bpp): the primary outcome

Download size of Basis for the level-0 quality of v3, divided by the size of v3:

**1.17x to 4.07x, median 2.20x, mean 2.20x. Basis needs more than 1.05x on 30 materials, less than 0.95x on 0, between on 0 (of 30). The word of the rule: CODEC A IS SMALLER.**

Level 0 at equal download size, v3 minus Basis: +0.74 to +9.46 dB, median +4.30, mean +4.21; above on 30, below on 0, level on 0 (of 30 with a Basis mix of that size).

Plain ASTC needs 1.64x to 5.56x the size of v3 (median 2.60x). Basis makes that download 0.69 to 1.02 times as large as plain ASTC (median 0.85).
GPU memory of that Basis mix, unpacked to ASTC, against the file of v3: 2.29x to 6.01x, median 2.87x.

## v3s (4.680 chain bpp)

Download size of Basis for the level-0 quality of v3s, divided by the size of v3s:

**1.04x to 3.76x, median 2.18x, mean 2.13x. Basis needs more than 1.05x on 29 materials, less than 0.95x on 0, between on 1 (of 30). The word of the rule: CODEC A IS SMALLER.**

Level 0 at equal download size, v3s minus Basis: +0.23 to +8.94 dB, median +4.19, mean +3.97; above on 30, below on 0, level on 0 (of 30 with a Basis mix of that size).

Plain ASTC needs 1.39x to 5.13x the size of v3s (median 2.40x). Basis makes that download 0.69 to 1.00 times as large as plain ASTC (median 0.86).
GPU memory of that Basis mix, unpacked to ASTC, against the file of v3s: 1.84x to 5.58x, median 2.85x.

## v2 (4.597 chain bpp)

Download size of Basis for the level-0 quality of v2, divided by the size of v2:

**1.19x to 4.15x, median 2.26x, mean 2.25x. Basis needs more than 1.05x on 30 materials, less than 0.95x on 0, between on 0 (of 30). The word of the rule: CODEC A IS SMALLER.**

Level 0 at equal download size, v2 minus Basis: +0.67 to +9.35 dB, median +4.48, mean +4.24; above on 30, below on 0, level on 0 (of 30 with a Basis mix of that size).

Plain ASTC needs 1.56x to 5.68x the size of v2 (median 2.65x). Basis makes that download 0.72 to 1.00 times as large as plain ASTC (median 0.85).
GPU memory of that Basis mix, unpacked to ASTC, against the file of v2: 2.07x to 6.13x, median 2.93x.

## Per material, against v3

| material | kind | v3 level 0 | Basis size for that quality | Basis mix | plain ASTC size for that quality | v3 minus Basis at equal size |
|---|---|---|---|---|---|---|
| Asphalt022 | Asphalt | 32.83 | 2.39x (11.22 bpp) | three textures: 8x8 5x5 6x6 | 2.84x | +5.18 dB |
| Wood040 | Wood | 40.25 | 2.17x (10.20 bpp) | three textures, AO and roughness as L+A: 5x5 6x6 10x10 | 2.73x | +5.12 dB |
| Fabric082C | Fabric | 53.40 | 2.20x (10.31 bpp) | three textures: 8x8 5x5 5x5 | 3.17x | +4.26 dB |
| WoodFloor059 | WoodFloor | 43.41 | 1.45x (6.80 bpp) | three textures: 6x6 10x10 6x6q75 | 1.64x | +1.65 dB |
| Concrete007 | Concrete | 42.48 | 2.16x (10.15 bpp) | three textures, AO and roughness as L+A: 10x10 5x5 6x6 | 2.60x | +3.72 dB |
| Planks023B | Planks | 40.97 | 1.82x (8.54 bpp) | color+AO, normal XY+roughness: 6x6 5x5 | 2.15x | +2.38 dB |
| Planks023C | Planks | 40.82 | 2.06x (9.67 bpp) | color, normal XY+roughness+AO: 8x8 4x4 | 2.28x | +2.68 dB |
| PavingStones068 | PavingStones | 33.82 | 2.43x (11.41 bpp) | three textures, AO and roughness as L+A: 5x5 6x6 8x8q75 | 2.39x | +4.34 dB |
| PavingStones027 | PavingStones | 33.68 | 2.30x (10.79 bpp) | three textures: 6x6 5x5 10x10 | 2.60x | +4.92 dB |
| Rock053 | Rock | 31.93 | 2.20x (10.30 bpp) | three textures: 6x6 5x5 12x12 | 2.28x | +3.77 dB |
| Ground041 | Ground | 28.07 | 2.00x (9.37 bpp) | three textures, AO and roughness as L+A: 8x8 5x5 10x10q75 | 2.28x | +3.96 dB |
| Gravel028 | Gravel | 27.66 | 2.37x (11.13 bpp) | color+AO, normal XY+roughness: 5x5 5x5 | 2.60x | +5.08 dB |
| Tiles093 | Tiles | 32.58 | 2.07x (9.69 bpp) | color+roughness, normal XY+AO: 10x10 4x4 | 2.39x | +4.05 dB |
| WoodFloor026 | WoodFloor | 43.77 | 1.87x (8.77 bpp) | three textures: 6x6 8x8 6x6 | 2.28x | +3.14 dB |
| PavingStones016 | PavingStones | 36.16 | 2.80x (13.14 bpp) | three textures, AO and roughness as L+A: 6x6 5x5 6x6 | 3.49x | +5.42 dB |
| WoodFloor021 | WoodFloor | 44.85 | 1.61x (7.56 bpp) | three textures: 6x6 12x12 6x6 | 1.84x | +2.56 dB |
| Asphalt029B | Asphalt | 34.31 | 2.41x (11.33 bpp) | three textures: 12x12 4x4 8x8 | 2.89x | +5.43 dB |
| Bricks061 | Bricks | 36.25 | 1.86x (8.75 bpp) | three textures: 8x8 5x5 10x10 | 2.15x | +3.33 dB |
| PavingStones009 | PavingStones | 36.58 | 2.31x (10.83 bpp) | color+roughness, normal XY+AO: 5x5 5x5 | 2.84x | +4.85 dB |
| Ground047 | Ground | 29.96 | 2.35x (11.02 bpp) | three textures: 12x12 4x4 10x10 | 2.84x | +5.91 dB |
| Bamboo002B | Bamboo | 43.48 | 1.46x (6.84 bpp) | color+roughness, normal XY+AO: 6x6 4x4q50 | 1.71x | +1.48 dB |
| RoofingTiles014D | RoofingTiles | 33.78 | 2.15x (10.07 bpp) | three textures: 10x10 5x5 6x6q75 | 2.39x | +3.90 dB |
| PaintedMetal008 | PaintedMetal | 34.54 | 2.85x (13.39 bpp) | three textures: 10x10 4x4 6x6 | 3.29x | +5.72 dB |
| PavingStones044 | PavingStones | 32.16 | 2.38x (11.18 bpp) | three textures: 6x6 5x5 8x8q75 | 2.60x | +4.63 dB |
| PavingStones019 | PavingStones | 37.24 | 2.24x (10.52 bpp) | color+roughness, normal XY+AO: 5x5 5x5 | 2.60x | +4.43 dB |
| Fabric056 | Fabric | 43.72 | 4.07x (19.09 bpp) | three textures: 4x4 4x4 5x5 | 5.56x | +9.46 dB |
| Ground092C | Ground | 40.00 | 1.65x (7.74 bpp) | three textures: 10x10 6x6 6x6 | 2.29x | +2.67 dB |
| Leather035D | Leather | 39.61 | 2.60x (12.22 bpp) | three textures: 12x12q75 4x4 6x6 | 3.54x | +6.48 dB |
| WoodFloor038 | WoodFloor | 46.83 | 2.71x (12.73 bpp) | three textures: 6x6 4x4 8x8 | 3.49x | +4.96 dB |
| Bamboo001A | Bamboo | 43.22 | 1.17x (5.48 bpp) | three textures: 10x10 5x5q75 8x8 | 1.64x | +0.74 dB |

Not equal between the methods: Basis and ASTC get the best mix per material, codec A has one recipe. The six level files of Basis are separate, so six file headers are counted (about 0.2%). The quality is PSNR; the lossy step of Basis is made for a perceptual measure.
