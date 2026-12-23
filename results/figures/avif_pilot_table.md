# The pilot of P42: the setup of AVIF, AVIF against AVIF only

Three materials that are not in the eight: acg_ground092b, acg_woodfloor066a, acg_carpet011. Level 0, 2048x2048. Each cell: the bytes of the setting against the reference at the same PSNR (mean difference of log bytes over the shared PSNR range, linear interpolation of log bytes over PSNR); in brackets the width of that range. Negative = fewer bytes than the reference. Written by `experiments/p42_avif.py pilot-report` from `results/avif_pilot_runs.jsonl` (1416 records). No file of a curve is below 32768 bytes; a curve has 2 points or more.

## Part 1: encoder speed (10 bit, color matrix 1, tune psnr, 4 quality points; reference: speed 4)

### stream color

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| speed 0 | +0.50% (14 dB) | +1.3% (14 dB) | -2.5% (21 dB) | -0.22% |
| speed 1 | +0.89% (14 dB) | +1.4% (14 dB) | -2.1% (21 dB) | +0.05% |
| speed 2 | -0.14% (14 dB) | -0.64% (14 dB) | -1.9% (21 dB) | -0.89% |
| speed 3 | -0.34% (14 dB) | -1.6% (14 dB) | -1.4% (21 dB) | -1.1% |
| speed 4 | +0.00% (14 dB) | +0.00% (14 dB) | +0.00% (21 dB) | +0.00% |
| speed 6 | +14.0% (14 dB) | +24.5% (13 dB) | +4.5% (21 dB) | +14.3% |
| speed 8 | +18.2% (8 dB) | +24.6% (9 dB) | +7.4% (21 dB) | +16.7% |

### stream nx

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| speed 0 | -3.4% (17 dB) | +3.7% (14 dB) | -2.4% (21 dB) | -0.71% |
| speed 1 | -3.1% (17 dB) | +2.2% (14 dB) | -2.1% (21 dB) | -1.0% |
| speed 2 | -3.3% (17 dB) | +0.95% (14 dB) | -2.0% (21 dB) | -1.4% |
| speed 3 | -3.2% (17 dB) | +0.67% (14 dB) | -1.6% (21 dB) | -1.4% |
| speed 4 | +0.00% (17 dB) | +0.00% (14 dB) | +0.00% (22 dB) | +0.00% |
| speed 6 | +8.3% (16 dB) | +13.6% (13 dB) | -0.03% (22 dB) | +7.3% |
| speed 8 | +9.2% (10 dB) | +15.8% (8 dB) | +0.86% (22 dB) | +8.6% |

### stream rough

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| speed 0 | -1.5% (22 dB) | -2.3% (16 dB) | -1.5% (16 dB) | -1.8% |
| speed 1 | -2.2% (22 dB) | -1.5% (16 dB) | -1.5% (16 dB) | -1.7% |
| speed 2 | -2.5% (22 dB) | -2.2% (16 dB) | -1.0% (16 dB) | -1.9% |
| speed 3 | -2.8% (22 dB) | -3.2% (16 dB) | -0.48% (16 dB) | -2.1% |
| speed 4 | +0.00% (22 dB) | +0.00% (16 dB) | +0.00% (16 dB) | +0.00% |
| speed 6 | +2.1% (22 dB) | +10.4% (15 dB) | +2.9% (16 dB) | +5.1% |
| speed 8 | +3.1% (13 dB) | +9.2% (10 dB) | +12.1% (16 dB) | +8.1% |

### Encode time of one stream of 2048x2048, mean over 3 materials x 4 qualities, one thread for each encode, [14] workers on 18 logical CPUs (wall seconds / CPU seconds)

| speed | color | nx | rough |
|---|---|---|---|
| 0 | 93.2 / 91.1 (max 193) | 54.4 / 53.4 (max 127) | 51.5 / 49.8 (max 80) |
| 1 | 44.8 / 43.4 (max 63) | 27.7 / 26.5 (max 38) | 25.9 / 24.5 (max 39) |
| 2 | 35.0 / 33.2 (max 52) | 21.2 / 20.2 (max 29) | 18.8 / 18.3 (max 28) |
| 3 | 24.0 / 22.1 (max 37) | 15.2 / 13.9 (max 24) | 13.1 / 12.6 (max 19) |
| 4 | 12.1 / 11.4 (max 19) | 6.0 / 5.6 (max 11) | 5.1 / 4.9 (max 7) |
| 6 | 1.5 / 1.3 (max 3) | 1.0 / 0.9 (max 2) | 0.8 / 0.8 (max 2) |
| 8 | 0.9 / 0.7 (max 2) | 0.5 / 0.4 (max 1) | 0.3 / 0.3 (max 1) |

## Part 2: setup (speed 4)

### color: matrix and depth, tune psnr (reference: BT.709, 10 bit)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| identity, 8 bit | +22.4% (14 dB) | +15.2% (13 dB) | +1.1% (18 dB) | +12.9% |
| identity, 10 bit | +17.3% (14 dB) | +8.4% (13 dB) | +0.49% (19 dB) | +8.7% |
| BT.709, 8 bit | +12.1% (11 dB) | +20.2% (9 dB) | +2.8% (16 dB) | +11.7% |
| BT.709, 10 bit | +0.00% (14 dB) | +0.00% (14 dB) | +0.00% (21 dB) | +0.00% |
| BT.601, 8 bit | +8.9% (11 dB) | +18.8% (9 dB) | +5.0% (17 dB) | +10.9% |
| BT.601, 10 bit | -0.42% (14 dB) | +1.1% (14 dB) | +2.3% (21 dB) | +0.99% |
| YCgCo, 8 bit | +5.7% (11 dB) | -1.5% (10 dB) | +8.7% (17 dB) | +4.3% |
| YCgCo, 10 bit | -3.5% (14 dB) | -13.4% (14 dB) | +6.4% (21 dB) | -3.5% |

### color: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | -0.01% (14 dB) | +0.00% (14 dB) | +0.00% (21 dB) | -0.00% |
| iq | +5.8% (12 dB) | +23.7% (10 dB) | +13.9% (16 dB) | +14.5% |

### nx: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | +0.14% (17 dB) | +0.10% (14 dB) | -0.00% (22 dB) | +0.08% |
| iq | +3.3% (14 dB) | +14.0% (14 dB) | +4.2% (21 dB) | +7.2% |

### ny: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | +0.60% (13 dB) | +0.65% (18 dB) | +0.00% (22 dB) | +0.42% |
| iq | +2.3% (13 dB) | +8.0% (15 dB) | +3.8% (21 dB) | +4.7% |

### rough: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | -0.04% (22 dB) | +0.31% (16 dB) | +0.03% (16 dB) | +0.10% |
| iq | +4.8% (18 dB) | +6.4% (14 dB) | +2.4% (15 dB) | +4.5% |

### ao: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | +0.35% (0 dB) | +0.34% (21 dB) | +0.01% (22 dB) | +0.23% |
| iq | +22.9% (0 dB) | +8.6% (17 dB) | +1.8% (22 dB) | +11.1% |

### gray streams: 8 bit (reference: 10 bit), tune psnr

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| nx | +1.1% (14 dB) | -1.1% (11 dB) | -0.29% (19 dB) | -0.09% |
| ny | +0.91% (11 dB) | +1.1% (15 dB) | -0.15% (19 dB) | +0.62% |
| rough | +1.1% (19 dB) | +1.0% (14 dB) | +0.31% (14 dB) | +0.81% |
| ao | +3.3% (0 dB) | +1.5% (18 dB) | +0.33% (19 dB) | +1.7% |

### color: enable-chroma-deltaq=1 (reference: 0), BT.709, 10 bit, tune psnr

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| deltaq 1 | +0.07% (14 dB) | +0.55% (14 dB) | +0.09% (21 dB) | +0.24% |

### normal: one three-plane image, 10 bit, tune psnr (reference: separate X and Y, Z rebuilt, the best pair for each rate)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| three planes, identity | +1.3% (14 dB) | -6.9% (16 dB) | +29.0% (15 dB) | +7.8% |
| three planes, BT.709 | +14.1% (14 dB) | +11.1% (15 dB) | +33.3% (20 dB) | +19.5% |
