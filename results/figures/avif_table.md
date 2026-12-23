# P42: AVIF of level 0 against the v3c file, eight development materials, seed 0

The word of the rule: **LOST**. Median ratio 0.774, above 1 on 3 of 8.

Bytes, v3c: every file of its folder, as its reader needs them (latents.bin, weights.bin, weights_far.bin, header.json). Bytes, AVIF: the whole .avif files of the streams, containers included. v3sc: the bytes of its records, its header not counted (about 0.05%), because six of its eight folders are not on this Mac.

The search is exact over the encodes that were made: all 64 quality steps at speed 3 with tune psnr for each matrix and depth, and the other speeds and options within 3 steps of a chosen step. It is not a proof over every AVIF setting; a missed setting can only make AVIF smaller.

The AVIF decode uses this repo's floating point color conversion. A stock decoder can lose quality on 10-bit BT.709 color (Pillow: up to 3 steps), so this favors AVIF.

Ratio = the smallest AVIF download with the same or better level-0 PSNR (8 channels) / the download of our file. Above 1: our file is smaller. AVIF stores level 0 only. The normal is two gray images with Z rebuilt (layout xy) or one three-plane image (layout normal). The rule: `experiments/p42_avif.py`.

## Against v3c

| material | v3c: level 0, record | v3c bytes | AVIF bytes | AVIF level 0 | ratio | layout | color | normal X | normal Y | normal, 3 planes | roughness | AO |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tiles101 | 42.7925 dB, p0012 | 2450603 | 1056335 | 42.7932 dB | 0.431 | xy | q68, 10 bit, matrix 8, ssim, speed 3, 726739 B | q52, 10 bit, gray, psnr, speed 3, 98128 B | q54, 10 bit, gray, psnr, speed 0, 105502 B | - | q47, 8 bit, gray, psnr, speed 0, 120004 B | q55, 8 bit, gray, psnr, speed 0, 5962 B |
| Rock035 | 32.0948 dB, p0014 | 2450600 | 2664864 | 32.0949 dB | 1.087 | xy | q47, 10 bit, matrix 8, psnr, speed 0, 294774 B | q41, 10 bit, gray, psnr, speed 0, 1086766 B | q43, 10 bit, gray, psnr, speed 0, 1126488 B | - | q35, 10 bit, gray, psnr, speed 0, 110333 B | q35, 10 bit, gray, psnr, speed 3, 46503 B |
| Hutong wall | 34.9164 dB, p0016 | 2450602 | 1658030 | 34.9198 dB | 0.677 | xy | q52, 10 bit, matrix 8, psnr, speed 0, 372939 B | q41, 10 bit, gray, psnr, speed 0, 483539 B | q43, 10 bit, gray, psnr, speed 0, 525788 B | - | q38, 10 bit, gray, ssim, speed 3, 16215 B | q39, 10 bit, gray, psnr, speed 0, 259549 B |
| Ground054 | 32.1134 dB, p0018 | 2450606 | 2507510 | 32.1134 dB | 1.023 | xy | q51, 10 bit, matrix 8, psnr, speed 0, 712242 B | q41, 10 bit, gray, psnr, speed 0, 769198 B | q41, 10 bit, gray, psnr, speed 0, 770172 B | - | q41, 10 bit, gray, psnr, speed 0, 218308 B | q41, 10 bit, gray, psnr, speed 4, 37590 B |
| Woodfloor051 | 46.8265 dB, p0020 | 2450615 | 945654 | 46.8284 dB | 0.386 | xy | q82, 10 bit, matrix 8, psnr, speed 0, 641052 B | q73, 10 bit, gray, psnr, speed 4, 4208 B | q73, 8 bit, gray, psnr, speed 0, 130646 B | - | q71, 10 bit, gray, psnr, speed 3, 161472 B | q68, 8 bit, gray, psnr, speed 0, 8276 B |
| Fabric061 | 35.2114 dB, p0022 | 2450606 | 2780044 | 35.2143 dB | 1.134 | xy | q60, 10 bit, matrix 8, psnr, speed 0, 849459 B | q47, 10 bit, gray, psnr, speed 0, 643484 B | q47, 10 bit, gray, psnr, speed 0, 691307 B | - | q44, 10 bit, gray, ssim, speed 3, 94776 B | q47, 10 bit, gray, psnr, speed 0, 501018 B |
| Bark012 | 31.2969 dB, p0024 | 2450600 | 2134618 | 31.2982 dB | 0.871 | xy | q47, 10 bit, matrix 8, psnr, speed 0, 759096 B | q39, 10 bit, gray, psnr, speed 0, 608963 B | q35, 10 bit, gray, psnr, speed 0, 456487 B | - | q33, 10 bit, gray, ssim, speed 3, 137908 B | q30, 10 bit, gray, psnr, speed 0, 172164 B |
| Bricks059 | 35.4124 dB, p0026 | 2450607 | 1360440 | 35.4137 dB | 0.555 | xy | q57, 10 bit, matrix 8, psnr, speed 3, enable-chroma-deltaq=1, 567174 B | q43, 10 bit, gray, psnr, speed 0, 255031 B | q44, 10 bit, gray, psnr, speed 0, 314334 B | - | q43, 10 bit, gray, psnr, speed 0, 135401 B | q44, 10 bit, gray, psnr, speed 3, 88500 B |

Median 0.774, mean 0.771, above 1 on 3 of 8, ratio of the summed bytes 0.771. Total: AVIF 14.41 MiB, v3c 18.70 MiB.

## Against v3sc (does not change the word)

| material | v3sc: level 0, record | v3sc bytes | AVIF bytes | AVIF level 0 | ratio | layout | color | normal X | normal Y | normal, 3 planes | roughness | AO |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tiles101 | 41.9075 dB, c0524 | 2442992 | 952615 | 41.9100 dB | 0.390 | xy | q63, 10 bit, matrix 8, ssim, speed 3, 667546 B | q51, 10 bit, gray, psnr, speed 0, 92032 B | q47, 10 bit, gray, psnr, speed 0, 74272 B | - | q47, 10 bit, gray, psnr, speed 0, 113270 B | q54, 8 bit, gray, psnr, speed 0, 5495 B |
| Rock035 | 31.8213 dB, c0527 | 2442992 | 2571267 | 31.8234 dB | 1.053 | xy | q46, 10 bit, matrix 8, psnr, speed 0, 270933 B | q41, 10 bit, gray, psnr, speed 0, 1086766 B | q41, 10 bit, gray, psnr, speed 0, 1073795 B | - | q33, 10 bit, gray, psnr, speed 3, 97605 B | q33, 10 bit, gray, psnr, speed 3, 42168 B |
| Hutong wall | 34.7192 dB, c0530 | 2442992 | 1607266 | 34.7204 dB | 0.658 | xy | q52, 10 bit, matrix 8, psnr, speed 0, 372939 B | q41, 10 bit, gray, psnr, speed 0, 483539 B | q41, 10 bit, gray, psnr, speed 0, 498608 B | - | q43, 10 bit, gray, ssim, speed 3, 24349 B | q36, 10 bit, gray, psnr, speed 0, 227831 B |
| Ground054 | 32.0312 dB, c0531 | 2442992 | 2470252 | 32.0320 dB | 1.011 | xy | q51, 10 bit, matrix 8, psnr, speed 0, 712242 B | q41, 10 bit, gray, psnr, speed 0, 769198 B | q41, 10 bit, gray, psnr, speed 0, 770172 B | - | q39, 10 bit, gray, psnr, speed 0, 191263 B | q38, 10 bit, gray, ssim, speed 3, 27377 B |
| Woodfloor051 | 46.5551 dB, c0532 | 2442992 | 896629 | 46.5577 dB | 0.367 | xy | q81, 10 bit, matrix 8, psnr, speed 0, 580696 B | q76, 10 bit, gray, psnr, speed 4, 5243 B | q74, 8 bit, gray, psnr, speed 0, 137884 B | - | q71, 10 bit, gray, psnr, speed 3, 161472 B | q74, 8 bit, gray, psnr, speed 0, 11334 B |
| Fabric061 | 34.9822 dB, c0533 | 2442992 | 2690354 | 34.9853 dB | 1.101 | xy | q58, 10 bit, matrix 8, psnr, speed 0, 798788 B | q47, 10 bit, gray, psnr, speed 0, 643484 B | q47, 10 bit, gray, psnr, speed 0, 691307 B | - | q43, 8 bit, gray, psnr, speed 0, 88224 B | q46, 10 bit, gray, psnr, speed 0, 468551 B |
| Bark012 | 31.1268 dB, c0534 | 2442992 | 2080399 | 31.1275 dB | 0.852 | xy | q46, 10 bit, matrix 8, psnr, speed 0, 711622 B | q38, 8 bit, gray, psnr, speed 0, 601087 B | q35, 10 bit, gray, psnr, speed 0, 456487 B | - | q33, 10 bit, gray, psnr, speed 3, 139039 B | q30, 10 bit, gray, psnr, speed 0, 172164 B |
| Bricks059 | 35.1431 dB, c0535 | 2442992 | 1271513 | 35.1444 dB | 0.520 | xy | q54, 10 bit, matrix 8, psnr, speed 0, 497970 B | q43, 10 bit, gray, psnr, speed 3, 246181 B | q44, 10 bit, gray, psnr, speed 0, 314334 B | - | q43, 10 bit, gray, psnr, speed 3, 131406 B | q43, 10 bit, gray, psnr, speed 3, 81622 B |

Median 0.755, mean 0.744, above 1 on 3 of 8, ratio of the summed bytes 0.744. Total: AVIF 13.87 MiB, v3sc 18.64 MiB.

## Each layout of the normal, and each bit depth alone (bytes of the best mix)

| material | v3c target: xy | normal | 8-bit files only | 10-bit files only | v3sc target: xy | normal |
|---|---|---|---|---|---|---|
| Tiles101 | 1056335 | 1086115 | 1072275 | 1056844 | 952615 | 977021 |
| Rock035 | 2664864 | 2995627 | 2683277 | 2664864 | 2571267 | 2884210 |
| Hutong wall | 1658030 | 1924240 | 1672711 | 1658030 | 1607266 | 1863109 |
| Ground054 | 2507510 | 2756615 | 2521544 | 2507510 | 2470252 | 2716056 |
| Woodfloor051 | 945654 | 954358 | 996915 | 947064 | 896629 | 905131 |
| Fabric061 | 2780044 | 3124907 | 2790758 | 2780044 | 2690354 | 3022939 |
| Bark012 | 2134618 | 2451754 | 2146042 | 2134618 | 2080399 | 2385114 |
| Bricks059 | 1360440 | 1461107 | 1375607 | 1360440 | 1271513 | 1364472 |

## Pillow on the chosen color stream (PSNR of color that is lost against our decode; largest step)

| material | v3c target | v3sc target |
|---|---|---|
| Tiles101 | 0.000 dB, 0 | 0.000 dB, 0 |
| Rock035 | 0.000 dB, 0 | 0.000 dB, 0 |
| Hutong wall | 0.000 dB, 0 | 0.000 dB, 0 |
| Ground054 | 0.000 dB, 0 | 0.000 dB, 0 |
| Woodfloor051 | 0.000 dB, 0 | 0.000 dB, 0 |
| Fabric061 | 0.000 dB, 0 | 0.000 dB, 0 |
| Bark012 | 0.000 dB, 0 | 0.000 dB, 0 |
| Bricks059 | 0.000 dB, 0 | 0.000 dB, 0 |

## If v3c stores level 0 only (2113840 bytes of parts and the header of the folder: not a file that exists)

| material | bytes | ratio |
|---|---|---|
| Tiles101 | 2114971 | 0.499 |
| Rock035 | 2114968 | 1.260 |
| Hutong wall | 2114970 | 0.784 |
| Ground054 | 2114974 | 1.186 |
| Woodfloor051 | 2114983 | 0.447 |
| Fabric061 | 2114974 | 1.314 |
| Bark012 | 2114968 | 1.009 |
| Bricks059 | 2114975 | 0.643 |

Median 0.897, mean 0.893, above 1 on 4 of 8, ratio of the summed bytes 0.893.

## The strong setup against the setup of the note (both at the PSNR of v3sc)

Check 1 (the note made again): it matches.

| material | note setup, bytes | strong setup, bytes | strong / note |
|---|---|---|---|
| Tiles101 | 1578306 | 952615 | 0.604 |
| Rock035 | 3012239 | 2571267 | 0.854 |
| Hutong wall | 2096097 | 1607266 | 0.767 |
| Ground054 | 3076983 | 2470252 | 0.803 |
| Woodfloor051 | 1799465 | 896629 | 0.498 |
| Fabric061 | 3446691 | 2690354 | 0.781 |
| Bark012 | 2571350 | 2080399 | 0.809 |
| Bricks059 | 1803006 | 1271513 | 0.705 |

Summed: 0.750.

## FLIP with the picture of P39 (lower is better; the AVIF mix was chosen by PSNR, not by FLIP)

| material | score: AVIF | v3c | Basis rival of P39 | AVIF cases 1 to 5 | v3c cases 1 to 5 | Basis download / v3c, same FLIP | Basis download / v3c, same PSNR |
|---|---|---|---|---|---|---|---|
| Tiles101 | 0.03828 | 0.03944 | 0.03825 | 0.0042 0.0054 0.0026 0.0026 0.1766 | 0.0042 0.0053 0.0025 0.0025 0.1826 | 0.26 | 1.87 |
| Rock035 | 0.09175 | 0.09966 | 0.09789 | 0.0897 0.0813 0.0793 0.0786 0.1298 | 0.0908 0.0902 0.0891 0.0890 0.1391 | 1.97 | 2.23 |
| Hutong wall | 0.08168 | 0.07404 | 0.07367 | 0.0875 0.0794 0.0777 0.0781 0.0857 | 0.0770 0.0737 0.0721 0.0711 0.0764 | 1.27 | 2.33 |
| Ground054 | 0.09335 | 0.09483 | 0.09417 | 0.0921 0.0898 0.0903 0.0901 0.1044 | 0.0983 0.0912 0.0917 0.0920 0.1009 | 1.94 | 1.88 |
| Woodfloor051 | 0.02862 | 0.02696 | 0.02631 | 0.0181 0.0157 0.0150 0.0148 0.0796 | 0.0180 0.0141 0.0150 0.0152 0.0725 | 0.84 | 1.43 |
| Fabric061 | 0.06260 | 0.05493 | 0.05350 | 0.0602 0.0634 0.0631 0.0631 0.0632 | 0.0520 0.0564 0.0560 0.0558 0.0544 | 2.51 | 2.75 |
| Bark012 | 0.10267 | 0.12439 | 0.11893 | 0.1080 0.0918 0.0993 0.0988 0.1154 | 0.1360 0.1146 0.1178 0.1196 0.1340 | 1.32 | 2.24 |
| Bricks059 | 0.05837 | 0.05689 | 0.05625 | 0.0532 0.0461 0.0432 0.0430 0.1064 | 0.0548 0.0476 0.0454 0.0453 0.0914 | 1.27 | 1.95 |

AVIF has the lower score than v3c on 4 of 8.
The Basis downloads are whole mip chains; the AVIF download is level 0 only. Both Basis columns are against the counted bytes of the v3c record, without its header.

## What this test does not say

- A GPU cannot sample an AVIF file. The device must unpack it, to plain 8-bit textures or with one more lossy encode.
- No result here is a result about GPU memory, load time or decode cost. It is the size of the download alone.
- AVIF stores level 0 only and the device makes the mip levels; the v3c file pays for 12 levels. This favors AVIF.
- Development materials and one seed. They favor codec A.
- Quality is PSNR, which is not a perceptual measure.
- JPEG XL, WebP and a general compressor on top of a v3c file are not tested.
