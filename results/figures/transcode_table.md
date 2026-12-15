# The transcode of codec A (v3c) against Basis Universal, eight development materials

The v3c file is decoded one time and encoded to ASTC on the device. The rival is the smallest download (Basis Universal, or plain ASTC) that gives the same final level-0 quality on the GPU within the same limit on GPU memory. The limit `cap` is against the smallest plain ASTC chain of that quality. The figure of a material is the best ratio over its allowed mixes; 0 means that no mix is allowed. The rule: the docstring of `experiments/p37_transcode.py`, written before the first record.

## astcenc -fast on the device

| material | cap 1.00 | cap 1.25 | cap 1.50 | cap 2.00 |
|---|---|---|---|---|
| Hutong wall | 0.44x at 1.00x memory, 7.75 dB below the file | 0.98x at 1.25x memory, 4.59 dB below the file | 1.29x at 1.50x memory, 3.37 dB below the file | 1.69x at 1.96x memory, 1.71 dB below the file |
| Tiles101 | 0.30x at 1.00x memory, 12.38 dB below the file | 0.73x at 1.20x memory, 6.63 dB below the file | 0.97x at 1.46x memory, 4.52 dB below the file | 1.45x at 1.98x memory, 1.75 dB below the file |
| Ground054 | 0.51x at 1.00x memory, 6.13 dB below the file | 1.08x at 1.25x memory, 3.76 dB below the file | 1.24x at 1.47x memory, 3.11 dB below the file | 1.88x at 1.99x memory, 0.71 dB below the file |
| Woodfloor051 | 0.23x at 1.00x memory, 11.12 dB below the file | 0.23x at 1.22x memory, 10.46 dB below the file | 0.25x at 1.44x memory, 9.74 dB below the file | 0.25x at 1.83x memory, 8.70 dB below the file |
| Fabric061 | 0.51x at 1.00x memory, 9.75 dB below the file | 0.89x at 1.21x memory, 6.60 dB below the file | 1.56x at 1.41x memory, 3.94 dB below the file | 2.39x at 2.00x memory, 1.31 dB below the file |
| Rock035 | 1.01x at 1.00x memory, 5.85 dB below the file | 1.01x at 1.20x memory, 5.48 dB below the file | 1.71x at 1.47x memory, 2.54 dB below the file | 1.97x at 1.96x memory, 2.04 dB below the file |
| Bark012 | 0.42x at 1.00x memory, 7.82 dB below the file | 0.89x at 1.21x memory, 4.95 dB below the file | 1.45x at 1.46x memory, 2.74 dB below the file | 1.62x at 1.90x memory, 1.76 dB below the file |
| Bricks059 | 0.34x at 1.00x memory, 6.74 dB below the file | 0.34x at 1.22x memory, 6.16 dB below the file | 0.42x at 1.44x memory, 5.68 dB below the file | 1.26x at 1.87x memory, 2.18 dB below the file |
| **median of the eight** | **0.43x** (above 1 on 1) | **0.89x** (above 1 on 2) | **1.27x** (above 1 on 5) | **1.65x** (above 1 on 7) |

## astcenc -thorough on the device (the primary effort)

| material | cap 1.00 | cap 1.25 | cap 1.50 | cap 2.00 |
|---|---|---|---|---|
| Hutong wall | 0.83x at 1.00x memory, 6.25 dB below the file | 1.16x at 1.21x memory, 3.73 dB below the file | 1.60x at 1.48x memory, 2.22 dB below the file | 1.87x at 1.96x memory, 1.00 dB below the file |
| Tiles101 | 1.53x at 1.00x memory, 5.47 dB below the file | 1.19x at 1.22x memory, 3.29 dB below the file | 1.29x at 1.49x memory, 2.74 dB below the file | 1.63x at 1.96x memory, 0.93 dB below the file |
| Ground054 | 0.62x at 1.00x memory, 5.64 dB below the file | 1.18x at 1.24x memory, 3.41 dB below the file | 1.50x at 1.50x memory, 2.12 dB below the file | 1.88x at 1.99x memory, 0.68 dB below the file |
| Woodfloor051 | 0.33x at 1.00x memory, 6.49 dB below the file | 0.67x at 1.23x memory, 3.51 dB below the file | 0.79x at 1.41x memory, 2.61 dB below the file | 1.17x at 2.00x memory, 0.92 dB below the file |
| Fabric061 | 1.08x at 1.00x memory, 6.60 dB below the file | 1.56x at 1.24x memory, 3.89 dB below the file | 2.27x at 1.49x memory, 1.77 dB below the file | 2.69x at 1.97x memory, 0.65 dB below the file |
| Rock035 | 1.01x at 1.00x memory, 5.51 dB below the file | 1.38x at 1.21x memory, 3.56 dB below the file | 1.97x at 1.49x memory, 1.67 dB below the file | 1.97x at 1.88x memory, 1.44 dB below the file |
| Bark012 | 0.73x at 1.00x memory, 6.40 dB below the file | 1.37x at 1.19x memory, 2.84 dB below the file | 1.53x at 1.48x memory, 1.96 dB below the file | 1.90x at 1.88x memory, 0.82 dB below the file |
| Bricks059 | 0.62x at 1.00x memory, 5.13 dB below the file | 0.86x at 1.21x memory, 3.47 dB below the file | 1.25x at 1.40x memory, 2.23 dB below the file | 1.57x at 1.90x memory, 1.05 dB below the file |
| **median of the eight** | **0.78x** (above 1 on 3) | **1.19x** (above 1 on 6) | **1.52x** (above 1 on 7) | **1.88x** (above 1 on 8) |

## astcenc -exhaustive on the device

| material | cap 1.00 | cap 1.25 | cap 1.50 | cap 2.00 |
|---|---|---|---|---|
| Hutong wall | 1.08x at 1.00x memory, 5.51 dB below the file | 1.18x at 1.15x memory, 3.68 dB below the file | 1.60x at 1.48x memory, 2.19 dB below the file | 1.87x at 1.96x memory, 0.98 dB below the file |
| Tiles101 | 1.53x at 1.00x memory, 5.32 dB below the file | 1.19x at 1.22x memory, 3.21 dB below the file | 1.39x at 1.46x memory, 2.35 dB below the file | 1.69x at 1.96x memory, 0.88 dB below the file |
| Ground054 | 0.62x at 1.00x memory, 5.62 dB below the file | 1.18x at 1.24x memory, 3.40 dB below the file | 1.56x at 1.50x memory, 2.09 dB below the file | 1.88x at 1.99x memory, 0.68 dB below the file |
| Woodfloor051 | 0.62x at 1.00x memory, 5.03 dB below the file | 0.79x at 1.21x memory, 2.77 dB below the file | 1.10x at 1.50x memory, 1.22 dB below the file | 1.17x at 2.00x memory, 0.89 dB below the file |
| Fabric061 | 1.08x at 1.00x memory, 6.49 dB below the file | 1.59x at 1.24x memory, 3.83 dB below the file | 2.27x at 1.49x memory, 1.73 dB below the file | 2.69x at 1.97x memory, 0.63 dB below the file |
| Rock035 | 1.08x at 1.00x memory, 6.78 dB below the file | 1.38x at 1.21x memory, 3.52 dB below the file | 1.97x at 1.49x memory, 1.65 dB below the file | 1.97x at 1.88x memory, 1.42 dB below the file |
| Bark012 | 0.73x at 1.00x memory, 6.36 dB below the file | 1.44x at 1.19x memory, 2.81 dB below the file | 1.53x at 1.48x memory, 1.93 dB below the file | 1.90x at 1.88x memory, 0.81 dB below the file |
| Bricks059 | 0.62x at 1.00x memory, 5.05 dB below the file | 0.89x at 1.21x memory, 3.41 dB below the file | 1.26x at 1.40x memory, 2.19 dB below the file | 1.61x at 1.99x memory, 1.03 dB below the file |
| **median of the eight** | **0.91x** (above 1 on 4) | **1.19x** (above 1 on 6) | **1.55x** (above 1 on 8) | **1.88x** (above 1 on 8) |

## The rule

Primary outcome (cap 1.25, astcenc -thorough): the median figure is **1.19x**, above 1 on 6 of 8 materials. The word of the rule: **CLOSED**.

## The primary outcome, material by material

| material | v3c file: level 0, record | best allowed mix | its level 0 | its GPU memory | the rival | the rival's download | ratio |
|---|---|---|---|---|---|---|---|
| Hutong wall | 34.92 dB, p0016 | three textures, AO and roughness as L+A: 12x12 6x6 8x8 | 31.19 dB | 8.63 bpp (1.21x) | Basis three textures, AO and roughness as L+A: 10x10 6x6q75 12x12q75 | 5.43 bpp | 1.16x |
| Tiles101 | 42.79 dB, p0012 | three textures, AO and roughness as L+A: 5x5 8x8 10x10 | 39.51 dB | 11.23 bpp (1.22x) | Basis three textures: 5x5 8x8q75 10x10 | 5.57 bpp | 1.19x |
| Ground054 | 32.11 dB, p0018 | color+roughness, normal XY+AO: 12x12 5x5 | 28.70 dB | 8.04 bpp (1.24x) | Basis color+roughness, normal XY+AO: 8x8q50 6x6 | 5.54 bpp | 1.18x |
| Woodfloor051 | 46.83 dB, p0020 | three textures, AO and roughness as L+A: 8x8 12x12 12x12 | 43.31 dB | 5.06 bpp (1.23x) | Basis three textures, AO and roughness as L+A: 8x8 12x12 12x12q75 | 3.14 bpp | 0.67x |
| Fabric061 | 35.21 dB, p0022 | three textures, AO and roughness as L+A: 8x8 5x5 12x12 | 31.32 dB | 10.71 bpp (1.24x) | Basis three textures: 8x8 6x6 10x10 | 7.30 bpp | 1.56x |
| Rock035 | 32.09 dB, p0014 | three textures, AO and roughness as L+A: 10x10 5x5 12x12 | 28.54 dB | 9.76 bpp (1.21x) | Basis color+roughness, normal XY+AO: 12x12q75 5x5 | 6.46 bpp | 1.38x |
| Bark012 | 31.30 dB, p0024 | three textures, AO and roughness as L+A: 8x8 6x6 10x10 | 28.46 dB | 9.15 bpp (1.19x) | Basis three textures: 10x10 6x6 12x12 | 6.38 bpp | 1.37x |
| Bricks059 | 35.41 dB, p0026 | three textures, AO and roughness as L+A: 10x10 8x8 12x12 | 31.94 dB | 5.58 bpp (1.21x) | Basis color+AO, normal XY+roughness: 8x8 8x8q75 | 4.01 bpp | 0.86x |

## The upper limit: the file itself (with codec A's decoder at run time)

Basis needs 1.43x to 2.75x the size of the v3c file for the level-0 quality of the file, median 2.09x. Plain ASTC needs 1.64x to 3.22x, median 2.61x.

Limits: development materials and one seed, which favor codec A. The mix is chosen per material for every method. Quality is PSNR; the lossy step of Basis is made for a perceptual measure. The v3c file is 4.672 chain bpp.
