# Codec A (MLP 64,64) against the ASTC frontier, 2048, about 2.5 bpp, mip 0 only

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.

| material | redundancy predictor | ours dB (bpp, run) | ASTC dB (bpp, run) | gain dB | gain under 4-tap filtering dB | ASTC bpp for our quality (run) | memory ratio | MLP 16,16 gain dB (run) |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 0.58 | 32.08 (2.53, r0449) | 27.70 (2.68, r0480) | +4.38 | +4.77 | 6.13 (r0138) | 2.43x | +3.76 (r0468) |
| acg_tiles101 | 0.53 | 38.69 (2.53, r0748) | 30.61 (2.68, r0595) | +8.08 | +7.70 | 6.85 (r0607) | 2.71x | not run |
| acg_ground054 | 0.51 | 29.27 (2.53, r0747) | 26.52 (2.68, r0571) | +2.75 | +2.14 | 5.74 (r0580) | 2.27x | not run |
| acg_woodfloor051 | 0.43 | 43.55 (2.53, r0745) | 42.03 (2.68, r0525) | +1.51 | +1.43 | 3.78 (r0528) | 1.50x | not run |
| acg_fabric061 | 0.40 | 32.01 (2.53, r0750) | 26.83 (2.68, r0641) | +5.18 | +4.98 | 7.57 (r0653) | 3.00x | not run |
| acg_rock035 | 0.39 | 28.37 (2.53, r0746) | 23.47 (2.68, r0547) | +4.90 | +5.31 | 6.91 (r0560) | 2.74x | not run |
| acg_bark012 | 0.34 | 28.16 (2.53, r0749) | 25.34 (2.68, r0620) | +2.82 | +2.93 | 5.28 (r0627) | 2.09x | not run |
| standin_bricks | 0.25 | 31.38 (2.53, r0459) | 31.09 (2.68, r0161) | +0.29 | -0.28 | 3.07 (r0162) | 1.21x | not run |

Gain: 0.29 to 8.08 dB, median 3.60. Memory ratio at equal quality: 1.21x to 3.00x, median 2.35x.

Rank correlation (Spearman) between the predictor and the gain, 8 materials: 0.40
