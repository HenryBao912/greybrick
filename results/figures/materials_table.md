# Codec A (MLP 64,64) against the ASTC frontier, 2048, about 4 bpp, mip 0 only

Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.

| material | redundancy predictor | ours dB (bpp, run) | ASTC dB (bpp, run) | gain dB | gain under 4-tap filtering dB | ASTC bpp for our quality (run) | memory ratio | MLP 16,16 gain dB (run) |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 0.58 | 34.32 (4.03, r0458) | 30.02 (4.17, r0481) | +4.30 | +3.94 | 8.41 (r0145) | 2.09x | +3.21 (r0470) |
| acg_tiles101 | 0.53 | 41.24 (4.03, r0517) | 34.88 (4.17, r0599) | +6.36 | +5.73 | 9.98 (r0702) | 2.48x | +2.35 (r0742) |
| acg_ground054 | 0.51 | 31.76 (4.03, r0516) | 28.00 (4.17, r0575) | +3.76 | +2.65 | 9.13 (r0589) | 2.27x | +3.40 (r0741) |
| acg_woodfloor051 | 0.43 | 45.11 (4.03, r0514) | 44.47 (4.17, r0529) | +0.64 | +0.03 | 5.35 (r0533) | 1.33x | -0.96 (r0609) |
| acg_fabric061 | 0.40 | 34.49 (4.03, r0519) | 29.52 (4.17, r0645) | +4.97 | +4.77 | 10.70 (r0731) | 2.66x | +2.78 (r0744) |
| acg_rock035 | 0.39 | 31.21 (4.03, r0515) | 25.74 (4.17, r0551) | +5.47 | +4.68 | 9.78 (r0672) | 2.43x | +4.50 (r0688) |
| acg_bark012 | 0.34 | 30.65 (4.03, r0518) | 27.51 (4.17, r0624) | +3.14 | +2.34 | 8.02 (r0633) | 1.99x | +2.40 (r0743) |
| standin_bricks | 0.25 | 33.76 (4.03, r0463) | 32.76 (4.17, r0165) | +0.99 | +0.20 | 5.74 (r0169) | 1.43x | -0.88 (r0471) |

Gain: 0.64 to 6.36 dB, median 4.03. Memory ratio at equal quality: 1.33x to 2.66x, median 2.18x.

Rank correlation (Spearman) between the predictor and the gain, 8 materials: 0.38
