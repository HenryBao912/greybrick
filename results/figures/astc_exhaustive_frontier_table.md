# ASTC's full -exhaustive frontier, and the headline rules applied to it, 2048, eight materials

The tables made before this one use astcenc -thorough. Here all 216 block-size mixes (the six square block sizes) are scored from -exhaustive encodes. The decay-2 columns are seed 0; the headline table has three seeds.
Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped. All-channel PSNR. Our runs are the published ones.

| material | mip 0 only: ASTC best with at most 4.2 bpp, thorough, exhaustive dB (mix) | our 64,64, 32,32 cheap, 16,16 over the exhaustive one | memory ratio, mip 0 only: thorough, exhaustive | chain, decay 4: level 0 over ASTC at equal chain memory: thorough, exhaustive | levels 0 to 5 above exhaustive ASTC: decay 4, decay 2 | memory ratio, full chain, decay 4: thorough, exhaustive | memory ratio, full chain, decay 2: thorough, exhaustive |
|---|---|---|---|---|---|---|---|
| hutong_wall | 30.02, 30.08 (10x10 8x8 12x12) | +4.25, +3.73, +3.15 | 2.09x, 2.09x | +5.46, +5.41 | 6 of 6, 6 of 6 | 2.46x, 2.46x | 2.46x, 2.35x |
| acg_tiles101 | 34.88, 35.08 (8x8 10x10 12x12) | +6.16, +4.21, +2.15 | 2.48x, 2.27x | +7.91, +7.75 | 6 of 6, 6 of 6 | 2.46x, 2.35x | 2.14x, 2.14x |
| acg_ground054 | 28.00, 28.08 (10x10 8x8 12x12) | +3.68, +3.51, +3.32 | 2.27x, 2.09x | +4.50, +4.43 | 6 of 6, 6 of 6 | 2.67x, 2.46x | 2.46x, 2.46x |
| acg_woodfloor051 | 44.47, 45.00 (8x8 12x12 10x10) | +0.11, -0.15, -1.49 | 1.33x, 1.13x | +1.78, +1.38 | 6 of 6, 6 of 6 | 1.54x, 1.34x | 1.54x, 1.22x |
| acg_fabric061 | 29.52, 29.65 (10x10 8x8 12x12) | +4.84, +3.52, +2.65 | 2.66x, 2.66x | +6.18, +6.03 | 5 of 6, 6 of 6 | 3.13x, 3.13x | 2.92x, 2.92x |
| acg_rock035 | 25.74, 25.82 (10x10 8x8 12x12) | +5.40, +4.90, +4.43 | 2.43x, 2.43x | +6.68, +6.61 | 6 of 6, 6 of 6 | 2.86x, 2.86x | 2.86x, 2.86x |
| acg_bark012 | 27.51, 27.57 (10x10 8x8 12x12) | +3.08, +2.67, +2.34 | 1.99x, 1.99x | +4.09, +4.02 | 6 of 6, 6 of 6 | 2.35x, 2.35x | 2.21x, 2.21x |
| standin_bricks | 32.76, 32.87 (10x10 8x8 12x12) | +0.89, +0.09, -0.99 | 1.43x, 1.43x | +1.55, +1.45 | 6 of 6, 6 of 6 | 1.54x, 1.54x | 1.43x, 1.43x |

Against -exhaustive ASTC, 8 materials:
- 64,64 decoder over ASTC at mip 0 (at most 4.2 bpp): +0.11 to +6.16 dB, median +3.96.
- 32,32 cheap decoder: -0.15 to +4.90 dB, median +3.52. 16,16 decoder: -1.49 to +4.43 dB, median +2.50.
- Memory ratio, mip 0 only: 1.13x to 2.66x, median 2.09x (thorough: 1.33x to 2.66x, median 2.18x).
- Full chain, decay 4: level 0 over ASTC at equal chain memory +1.38 to +7.75 dB, median +4.92; memory ratio 1.34x to 3.13x, median 2.40x (thorough: 1.54x to 3.13x, median 2.46x); levels above ASTC 47 of 48.
- Full chain, decay 2: level 0 over ASTC at equal chain memory +1.22 to +7.12 dB, median +4.75; memory ratio 1.22x to 2.92x, median 2.28x (thorough: 1.43x to 2.92x, median 2.34x); levels above ASTC 48 of 48.
