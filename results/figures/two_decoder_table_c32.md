# One file, two decode costs: 64,64 and 32,32 MLPs on the same latents (run names end in "_a32_32_lw0.3")

2048x2048, mip 0 only, all-channel PSNR. Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.
"Alone" = the same decoder trained with its own latents, in its own file (earlier runs). One seed unless stated.

| material | file bpp (run) | big decoder dB, 7424 multiply-adds | against big alone | small decoder dB, 2688 multiply-adds (run) | against small alone | ASTC dB at its bpp (run) | big over ASTC | small over ASTC |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 4.039 (r0972) | 34.38 | +0.05 (r0458) | 33.81 (r0973) | -0.20 (r0990) | 30.02 at 4.17 (r0481) | +4.35 | +3.79 |
| acg_tiles101 | 4.039 (r0978) | 41.13 | -0.11 (r0517) | 39.29 (r0979) | -0.40 (r0992) | 34.88 at 4.17 (r0599) | +6.24 | +4.40 |
| acg_ground054 | 4.039 (r0980) | 31.77 | +0.02 (r0516) | 31.59 (r0981) | -0.02 (r0993) | 28.00 at 4.17 (r0575) | +3.78 | +3.59 |
| acg_woodfloor051 | 4.039 (r0982) | 45.32 | +0.21 (r0514) | 44.85 (r0983) | +0.08 (r0994) | 44.47 at 4.17 (r0529) | +0.84 | +0.37 |
| acg_fabric061 | 4.039 (r0984) | 34.29 | -0.20 (r0519) | 33.17 (r0985) | -0.45 (r0995) | 29.52 at 4.17 (r0645) | +4.77 | +3.65 |
| acg_rock035 | 4.039 (r0986) | 31.23 | +0.02 (r0515) | 30.71 (r0987) | -0.06 (r0996) | 25.74 at 4.17 (r0551) | +5.49 | +4.97 |
| acg_bark012 | 4.039 (r0988) | 30.70 | +0.05 (r0518) | 30.24 (r0989) | -0.15 (r0997) | 27.51 at 4.17 (r0624) | +3.19 | +2.73 |
| standin_bricks | 4.039 (r0976) | 33.65 | -0.10 (r0463) | 32.96 (r0977) | -0.34 (r0991) | 32.76 at 4.17 (r0165) | +0.89 | +0.20 |

Big decoder against big alone: -0.20 to +0.21 dB, median +0.02. Small decoder against small alone: -0.45 to +0.08 dB, median -0.17. Small decoder over ASTC: +0.20 to +4.97 dB, median +3.62 (8 materials).
