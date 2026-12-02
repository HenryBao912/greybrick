# One file, two decode costs: 64,64 and 16,16 MLPs on the same latents (run names end in "_lw0.3")

2048x2048, mip 0 only, all-channel PSNR. Hutong wall: downsampled from an 8K source. All others: ambientCG 2K files as shipped.
"Alone" = the same decoder trained with its own latents, in its own file (earlier runs). One seed unless stated.

| material | file bpp (run) | big decoder dB, 7424 multiply-adds | against big alone | small decoder dB, 1088 multiply-adds (run) | against small alone | ASTC dB at its bpp (run) | big over ASTC | small over ASTC |
|---|---|---|---|---|---|---|---|---|
| hutong_wall | 4.033 (r0903) | 34.32 | -0.01 (r0458) | 33.14 (r0904) | -0.09 (r0470) | 30.02 at 4.17 (r0481) | +4.30 | +3.12 |
| acg_tiles101 | 4.033 (r0907) | 40.79 | -0.45 (r0517) | 37.32 (r0908) | +0.08 (r0742) | 34.88 at 4.17 (r0599) | +5.91 | +2.43 |
| acg_ground054 | 4.033 (r0909) | 31.69 | -0.07 (r0516) | 31.24 (r0910) | -0.16 (r0741) | 28.00 at 4.17 (r0575) | +3.69 | +3.24 |
| acg_woodfloor051 | 4.033 (r0911) | 45.16 | +0.05 (r0514) | 43.78 (r0912) | +0.27 (r0609) | 44.47 at 4.17 (r0529) | +0.69 | -0.69 |
| acg_fabric061 | 4.033 (r0913) | 34.27 | -0.22 (r0519) | 32.01 (r0914) | -0.29 (r0744) | 29.52 at 4.17 (r0645) | +4.75 | +2.49 |
| acg_rock035 | 4.033 (r0915) | 31.18 | -0.03 (r0515) | 30.05 (r0916) | -0.20 (r0688) | 25.74 at 4.17 (r0551) | +5.44 | +4.31 |
| acg_bark012 | 4.033 (r0917) | 30.70 | +0.06 (r0518) | 29.49 (r0918) | -0.43 (r0743) | 27.51 at 4.17 (r0624) | +3.19 | +1.97 |
| standin_bricks | 4.033 (r0905) | 33.64 | -0.11 (r0463) | 32.18 (r0906) | +0.29 (r0471) | 32.76 at 4.17 (r0165) | +0.88 | -0.59 |

Big decoder against big alone: -0.45 to +0.06 dB, median -0.05. Small decoder against small alone: -0.43 to +0.29 dB, median -0.13. Small decoder over ASTC: -0.69 to +4.31 dB, median +2.46 (8 materials).
