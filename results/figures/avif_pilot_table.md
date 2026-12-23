# The pilot of P42: the setup of AVIF, AVIF against AVIF only

Three materials that are not in the eight: acg_ground092b, acg_woodfloor066a, acg_carpet011. Level 0, 2048x2048. Each cell: the bytes of the setting against the reference at the same PSNR (mean difference of log bytes over the shared PSNR range, linear interpolation of log bytes over PSNR); in brackets the width of that range. Negative = fewer bytes than the reference. Written by `experiments/p42_avif.py pilot-report` from `results/avif_pilot_runs.jsonl` (1416 records). No point is below 32768 bytes.

## Part 1: encoder speed (10 bit, color matrix 1, tune psnr, 4 quality points; reference: speed 4)

### stream color

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| speed 0 | +0.5% (14 dB) | +1.3% (14 dB) | -2.5% (21 dB) | -0.2% |
| speed 1 | +0.9% (14 dB) | +1.4% (14 dB) | -2.1% (21 dB) | +0.0% |
| speed 2 | -0.1% (14 dB) | -0.6% (14 dB) | -1.9% (21 dB) | -0.9% |
| speed 3 | -0.3% (14 dB) | -1.6% (14 dB) | -1.4% (21 dB) | -1.1% |
| speed 4 | +0.0% (14 dB) | +0.0% (14 dB) | +0.0% (21 dB) | +0.0% |
| speed 6 | +14.0% (14 dB) | +24.5% (13 dB) | +4.5% (21 dB) | +14.3% |
| speed 8 | +18.1% (13 dB) | +27.5% (13 dB) | +7.4% (21 dB) | +17.7% |

### stream nx

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| speed 0 | -3.4% (17 dB) | +3.7% (14 dB) | -2.4% (21 dB) | -0.7% |
| speed 1 | -3.1% (17 dB) | +2.2% (14 dB) | -2.1% (21 dB) | -1.0% |
| speed 2 | -3.3% (17 dB) | +1.0% (14 dB) | -2.0% (21 dB) | -1.4% |
| speed 3 | -3.2% (17 dB) | +0.7% (14 dB) | -1.6% (21 dB) | -1.4% |
| speed 4 | +0.0% (17 dB) | +0.0% (14 dB) | +0.0% (22 dB) | +0.0% |
| speed 6 | +8.3% (16 dB) | +13.6% (13 dB) | -0.0% (22 dB) | +7.3% |
| speed 8 | +14.1% (16 dB) | +15.5% (13 dB) | +0.9% (22 dB) | +10.1% |

### stream rough

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| speed 0 | -1.5% (22 dB) | -2.3% (16 dB) | -1.5% (16 dB) | -1.8% |
| speed 1 | -2.2% (22 dB) | -1.5% (16 dB) | -1.5% (16 dB) | -1.7% |
| speed 2 | -2.5% (22 dB) | -2.2% (16 dB) | -1.0% (16 dB) | -1.9% |
| speed 3 | -2.8% (22 dB) | -3.2% (16 dB) | -0.5% (16 dB) | -2.1% |
| speed 4 | +0.0% (22 dB) | +0.0% (16 dB) | +0.0% (16 dB) | +0.0% |
| speed 6 | +2.1% (22 dB) | +10.4% (15 dB) | +2.9% (16 dB) | +5.1% |
| speed 8 | +3.2% (22 dB) | +13.3% (15 dB) | +12.1% (16 dB) | +9.5% |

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
| identity, 10 bit | +17.3% (14 dB) | +8.4% (13 dB) | +0.5% (19 dB) | +8.7% |
| BT.709, 8 bit | +12.1% (11 dB) | +20.2% (9 dB) | +2.8% (16 dB) | +11.7% |
| BT.709, 10 bit | +0.0% (14 dB) | +0.0% (14 dB) | +0.0% (21 dB) | +0.0% |
| BT.601, 8 bit | +8.9% (11 dB) | +18.8% (9 dB) | +5.0% (17 dB) | +10.9% |
| BT.601, 10 bit | -0.4% (14 dB) | +1.1% (14 dB) | +2.3% (21 dB) | +1.0% |
| YCgCo, 8 bit | +5.7% (11 dB) | -1.5% (10 dB) | +8.7% (17 dB) | +4.3% |
| YCgCo, 10 bit | -3.5% (14 dB) | -13.4% (14 dB) | +6.4% (21 dB) | -3.5% |

### color: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | -0.0% (14 dB) | +0.0% (14 dB) | +0.0% (21 dB) | -0.0% |
| iq | +6.4% (14 dB) | +25.6% (11 dB) | +13.9% (16 dB) | +15.3% |

### nx: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | +0.1% (17 dB) | +0.1% (14 dB) | -0.0% (22 dB) | +0.1% |
| iq | +5.6% (17 dB) | +14.0% (14 dB) | +4.2% (21 dB) | +7.9% |

### ny: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | +1.0% (17 dB) | +0.7% (18 dB) | +0.0% (22 dB) | +0.6% |
| iq | +7.1% (17 dB) | +10.4% (18 dB) | +3.8% (21 dB) | +7.1% |

### rough: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | -0.0% (22 dB) | +0.3% (16 dB) | +0.0% (16 dB) | +0.1% |
| iq | +3.7% (22 dB) | +9.8% (16 dB) | +2.6% (16 dB) | +5.3% |

### ao: tune, 10 bit (reference: psnr)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| ssim | +0.3% (1 dB) | +0.3% (21 dB) | +0.0% (22 dB) | +0.2% |
| iq | +21.6% (1 dB) | +10.5% (21 dB) | +1.8% (22 dB) | +11.3% |

### gray streams: 8 bit (reference: 10 bit), tune psnr

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| nx | +1.1% (14 dB) | -1.1% (11 dB) | -0.3% (19 dB) | -0.1% |
| ny | +1.2% (15 dB) | +1.1% (15 dB) | -0.1% (19 dB) | +0.7% |
| rough | +1.1% (19 dB) | +1.0% (14 dB) | +0.3% (14 dB) | +0.8% |
| ao | +5.4% (1 dB) | +1.5% (18 dB) | +0.3% (19 dB) | +2.4% |

### color: enable-chroma-deltaq=1 (reference: 0), BT.709, 10 bit, tune psnr

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| deltaq 1 | +0.1% (14 dB) | +0.6% (14 dB) | +0.1% (21 dB) | +0.2% |

### normal: one three-plane image, 10 bit, tune psnr (reference: separate X and Y, Z rebuilt, the best pair for each rate)

| setting | acg_ground092b | acg_woodfloor066a | acg_carpet011 | mean |
|---|---|---|---|---|
| three planes, identity | -2.7% (17 dB) | -6.9% (16 dB) | +29.0% (15 dB) | +6.5% |
| three planes, BT.709 | +15.5% (16 dB) | +11.1% (15 dB) | +33.3% (20 dB) | +20.0% |
