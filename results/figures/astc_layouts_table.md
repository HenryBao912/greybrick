# ASTC -exhaustive with five texture layouts against codec A, full mip chain, 8 materials

Codec A: the headline runs (4.57 chain bpp, mean of the seeds). ASTC: every mix of the six square block sizes of every layout,
astcenc -exhaustive, levels 0 to 5 (`experiments/p18_astc_layouts.py`, records in `results/astc_layout_runs.jsonl`).
Layouts: three textures = color + normal + packed_rg0; three textures, AO and roughness as L+A = color + normal + packed_la; color+AO, normal XY+roughness = color_ao + nxy_rough; color+roughness, normal XY+AO = color_rough + nxy_ao; color, normal XY+roughness+AO = color + nxy_rough_ao.
Normal XY textures are plain linear textures; Z is rebuilt from X and Y before scoring, as a shader does.
Equal memory = ASTC's best mix whose chain is not larger than codec A's (level-0 bpp at most 0.75 x 1.01 x codec A's chain bpp).
Equal quality = ASTC's cheapest mix that reaches codec A's level-0 PSNR; ratio = its chain bpp / codec A's.
Check of the first layout against the mixes of P13.5 (`results/astc_exhaustive_mixes.json`): largest PSNR difference 0.0000 dB.

## Level 0 of codec A over ASTC at equal chain memory, dB

| material | three textures | three textures, AO and roughness as L+A | color+AO, normal XY+roughness | color+roughness, normal XY+AO | color, normal XY+roughness+AO | best of all layouts | best mix |
|---|---|---|---|---|---|---|---|
| hutong_wall | +5.17 | +5.13 | +4.58 | +5.39 | +5.71 | +4.58 | color+AO, normal XY+roughness: 10x10 8x8 |
| acg_tiles101 | +7.15 | +7.11 | +5.87 | +6.36 | +5.90 | +5.87 | color+AO, normal XY+roughness: 8x8 10x10 |
| acg_ground054 | +4.31 | +4.30 | +4.13 | +3.83 | +4.22 | +3.83 | color+roughness, normal XY+AO: 10x10 8x8 |
| acg_woodfloor051 | +1.22 | +1.11 | +1.36 | +2.43 | +1.12 | +1.11 | three textures, AO and roughness as L+A: 10x10 12x12 10x10 |
| acg_fabric061 | +5.78 | +5.73 | +5.56 | +5.34 | +5.51 | +5.34 | color+roughness, normal XY+AO: 10x10 8x8 |
| acg_rock035 | +6.43 | +6.42 | +5.64 | +5.61 | +5.93 | +5.61 | color+roughness, normal XY+AO: 10x10 8x8 |
| acg_bark012 | +3.81 | +3.77 | +4.13 | +4.13 | +4.19 | +3.77 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 |
| standin_bricks | +1.19 | +1.14 | +1.45 | +1.57 | +1.60 | +1.14 | three textures, AO and roughness as L+A: 10x10 10x10 12x12 |

## Memory ratio at equal level-0 quality (ASTC chain bpp / codec A chain bpp)

| material | three textures | three textures, AO and roughness as L+A | color+AO, normal XY+roughness | color+roughness, normal XY+AO | color, normal XY+roughness+AO | best of all layouts | cheapest mix (seed 0) | it is above codec A by (seed mean) |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 2.38x | 2.25x | 2.54x | 2.71x | 3.38x | 2.25x | three textures, AO and roughness as L+A: 10x10 5x5 10x10 | +0.05 dB |
| acg_tiles101 | 2.14x | 2.14x | 2.54x | 2.54x | 2.54x | 2.14x | three textures: 5x5 10x10 12x12 | +0.23 dB |
| acg_ground054 | 2.46x | 2.35x | 2.67x | 2.54x | 2.92x | 2.35x | three textures, AO and roughness as L+A: 8x8 5x5 12x12 | +0.03 dB |
| acg_woodfloor051 | 1.22x | 1.18x | 1.42x | 1.67x | 1.42x | 1.18x | three textures: 8x8 12x12 10x10 | +0.04 dB |
| acg_fabric061 | 2.84x | 2.67x | 3.00x | 3.38x | 3.38x | 2.67x | three textures, AO and roughness as L+A: 8x8 5x5 8x8 | +0.06 dB |
| acg_rock035 | 2.86x | 2.86x | 2.60x | 2.60x | 2.60x | 2.60x | color+AO, normal XY+roughness: 12x12 4x4 | +1.05 dB |
| acg_bark012 | 2.21x | 2.21x | 2.54x | 2.54x | 2.92x | 2.21x | three textures: 8x8 6x6 8x8 | +0.06 dB |
| standin_bricks | 1.43x | 1.43x | 1.63x | 1.63x | 1.63x | 1.43x | three textures: 8x8 8x8 12x12 | +0.19 dB |

## Per map at equal chain memory, level 0: codec A minus the best ASTC mix of all layouts, dB

The score that picks a mix, and codec A's training loss, is the error over all 8 channels together. A single map can be below ASTC.

| material | color | normal | roughness | AO | all 8 channels |
|---|---|---|---|---|---|
| hutong_wall | +2.19 | +5.70 | +5.28 | +3.44 | +4.58 |
| acg_tiles101 | +6.48 | +4.13 | +6.21 | +10.14 | +5.87 |
| acg_ground054 | +2.29 | +5.09 | +1.65 | +2.11 | +3.83 |
| acg_woodfloor051 | +2.13 | -1.19 | -2.04 | -1.03 | +1.11 |
| acg_fabric061 | +4.84 | +5.55 | +5.49 | +5.52 | +5.34 |
| acg_rock035 | +0.66 | +6.54 | +1.27 | +4.99 | +5.61 |
| acg_bark012 | +1.89 | +5.28 | +2.35 | +1.54 | +3.77 |
| standin_bricks | +0.29 | +2.50 | -1.59 | +0.15 | +1.14 |

Codec A is below ASTC on 4 of 32 maps: acg_woodfloor051 normal (-1.19); acg_woodfloor051 roughness (-2.04); acg_woodfloor051 ao (-1.03); standin_bricks roughness (-1.59).

## Summary over the materials

| | three textures | three textures, AO and roughness as L+A | color+AO, normal XY+roughness | color+roughness, normal XY+AO | color, normal XY+roughness+AO | best of all layouts |
|---|---|---|---|---|---|---|
| level 0 at equal chain memory | +1.19 to +7.15 dB, median +4.74, mean +4.38 | +1.11 to +7.11 dB, median +4.71, mean +4.34 | +1.36 to +5.87 dB, median +4.35, mean +4.09 | +1.57 to +6.36 dB, median +4.73, mean +4.33 | +1.12 to +5.93 dB, median +4.87, mean +4.27 | +1.11 to +5.87 dB, median +4.20, mean +3.91 |
| memory ratio at equal level-0 quality | 1.22x to 2.86x, median 2.30x, mean 2.19x | 1.18x to 2.86x, median 2.23x, mean 2.14x | 1.42x to 3.00x, median 2.54x, mean 2.37x | 1.63x to 3.38x, median 2.54x, mean 2.45x | 1.42x to 3.38x, median 2.76x, mean 2.60x | 1.18x to 2.67x, median 2.23x, mean 2.10x |
| the same, on straight lines between ASTC's frontier mixes | 1.19x to 2.81x, median 2.25x, mean 2.13x | 1.13x to 2.81x, median 2.17x, mean 2.09x | 1.36x to 2.93x, median 2.42x, mean 2.26x | 1.58x to 3.08x, median 2.41x, mean 2.32x | 1.35x to 3.18x, median 2.58x, mean 2.44x | 1.13x to 2.63x, median 2.17x, mean 2.05x |
| levels 0 to 5 above ASTC, all seeds | 144 of 144 | 144 of 144 | 144 of 144 | 144 of 144 | 144 of 144 | 144 of 144 |

The ratio in the second row uses a real mix, so ASTC is then above codec A by the amount in the last column of the table above it.
The third row removes that step: it reads ASTC's memory at exactly codec A's quality from a straight line between two mixes. No texture can use such a mix; the row shows how much of the ratio is the step.
