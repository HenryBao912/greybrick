# The v3c file against Basis Universal by FLIP of a rendered picture, 8 materials (dev)

Level 0, five lit cases, FLIP (flip-evaluator 1.7, LDR, 67 pixels per degree) against the picture of the uncompressed maps.
The figure = the smallest Basis download whose score is at most the score of the v3c decode / the v3c download.
Equal download = a Basis mix of at most 1.01 times the v3c download (the allowance of P32).
The rule, the picture and the checks: `experiments/p39_flip.py`. Records: `results/flip/dev/`.

| material | v3c: level 0, record | v3c score | figure | with 0.0001 more | with 0.001 more | the rival | its PSNR of the maps | best Basis score at equal download | mixes scored | clipped, most of five cases |
|---|---|---|---|---|---|---|---|---|---|---|
| Hutong wall | 34.92 dB, p0016 | 0.07404 | 1.27x | 1.27x | 1.27x | three textures: 10x10 6x6 12x12q50 | 31.34 dB | 0.08902 | 3434 of 12636 | 5.91% |
| Tiles101 | 42.79 dB, p0012 | 0.03944 | 0.26x | 0.26x | 0.26x | color+roughness, normal XY+AO: 12x12q50 12x12q75 | 28.76 dB | 0.01574 | 5071 of 12636 | 6.01% |
| Ground054 | 32.11 dB, p0018 | 0.09483 | 1.94x | 1.94x | 1.88x | color+roughness, normal XY+AO: 12x12q75 4x4 | 30.41 dB | 0.11890 | 6890 of 12636 | 22.41% |
| Woodfloor051 | 46.83 dB, p0020 | 0.02696 | 0.84x | 0.84x | 0.84x | three textures: 10x10 10x10 8x8 | 43.43 dB | 0.02421 | 4913 of 12636 | 7.10% |
| Fabric061 | 35.21 dB, p0022 | 0.05493 | 2.51x | 2.51x | 2.51x | three textures: 5x5 5x5 12x12q50 | 32.39 dB | 0.10869 | 9186 of 12636 | 8.16% |
| Rock035 | 32.09 dB, p0014 | 0.09966 | 1.97x | 1.97x | 1.96x | color, normal XY+roughness+AO: 12x12q50 4x4 | 30.85 dB | 0.14477 | 6801 of 12636 | 4.70% |
| Bark012 | 31.30 dB, p0024 | 0.12439 | 1.32x | 1.32x | 1.32x | color, normal XY+roughness+AO: 8x8 6x6 | 28.05 dB | 0.14120 | 2233 of 12636 | 6.14% |
| Bricks059 | 35.41 dB, p0026 | 0.05689 | 1.27x | 1.27x | 1.25x | color+roughness, normal XY+AO: 8x8 6x6 | 33.23 dB | 0.06653 | 3439 of 12636 | 5.49% |

## The rule

Primary outcome: the median figure is **1.29x**, above 1 on 6 of 8 materials (the line for the count is 6). The word of the rule: **SMALL**.
Materials with no match: 0. They have no measured figure; in the median each one is the largest download of a mix / the v3c download.
Mean of the figure: 1.42x. Ratio of the summed downloads (the rivals / the v3c files, 8 matched materials): 1.42x.
With 0.0001 more allowed error the median is 1.29x, with 0.001 more it is 1.29x.
At equal download v3c has the lower error on 6 of 8; 0 have no feasible Basis mix there.

## The v3c file and its rival by other measures (the mixes of the primary search; a search with one of these measures can give another mix)

| material | | case 1 | case 2 | case 3 | case 4 | case 5 | clipped, each case | score at 94.82 pixels per degree | PSNR of the five pictures | FLIP of the color map | PSNR of the maps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Hutong wall | uncompressed | - | - | - | - | - | 5.9% 0.2% 0.3% 0.1% 1.2% | | | | |
| Hutong wall | v3c | 0.07698 | 0.07371 | 0.07205 | 0.07107 | 0.07637 | 5.3% 0.1% 0.2% 0.1% 1.0% | 0.06201 | 28.72 dB | 0.04127 | 34.92 dB |
| Hutong wall | rival | 0.07737 | 0.06657 | 0.07320 | 0.07325 | 0.07795 | 5.6% 0.2% 0.3% 0.1% 1.2% | 0.05806 | 26.24 dB | 0.04039 | 31.34 dB |
| Tiles101 | uncompressed | - | - | - | - | - | 0.0% 0.0% 0.0% 0.0% 6.0% | | | | |
| Tiles101 | v3c | 0.00418 | 0.00533 | 0.00254 | 0.00253 | 0.18263 | 0.0% 0.0% 0.0% 0.0% 5.6% | 0.03852 | 25.45 dB | 0.02736 | 42.79 dB |
| Tiles101 | rival | 0.01187 | 0.00920 | 0.00604 | 0.00606 | 0.15806 | 0.0% 0.0% 0.0% 0.0% 6.1% | 0.03782 | 24.65 dB | 0.11236 | 28.76 dB |
| Ground054 | uncompressed | - | - | - | - | - | 22.4% 0.2% 0.4% 0.3% 13.4% | | | | |
| Ground054 | v3c | 0.09832 | 0.09121 | 0.09173 | 0.09200 | 0.10089 | 20.7% 0.1% 0.3% 0.2% 12.9% | 0.07687 | 26.07 dB | 0.06705 | 32.11 dB |
| Ground054 | rival | 0.11408 | 0.08664 | 0.08861 | 0.08756 | 0.09395 | 18.5% 0.1% 0.1% 0.2% 12.6% | 0.07486 | 26.55 dB | 0.08188 | 30.41 dB |
| Woodfloor051 | uncompressed | - | - | - | - | - | 0.0% 0.0% 0.0% 0.0% 7.1% | | | | |
| Woodfloor051 | v3c | 0.01800 | 0.01414 | 0.01504 | 0.01518 | 0.07246 | 0.0% 0.0% 0.0% 0.0% 6.8% | 0.02275 | 37.44 dB | 0.02715 | 46.83 dB |
| Woodfloor051 | rival | 0.02199 | 0.01710 | 0.01733 | 0.01753 | 0.05760 | 0.0% 0.0% 0.0% 0.0% 7.0% | 0.02138 | 38.36 dB | 0.03445 | 43.43 dB |
| Fabric061 | uncompressed | - | - | - | - | - | 8.2% 0.2% 0.1% 0.1% 2.1% | | | | |
| Fabric061 | v3c | 0.05204 | 0.05639 | 0.05600 | 0.05580 | 0.05443 | 8.2% 0.1% 0.0% 0.0% 2.1% | 0.04349 | 30.34 dB | 0.03955 | 35.21 dB |
| Fabric061 | rival | 0.04384 | 0.04834 | 0.05800 | 0.05808 | 0.05922 | 8.2% 0.2% 0.0% 0.0% 2.0% | 0.04276 | 30.61 dB | 0.02822 | 32.39 dB |
| Rock035 | uncompressed | - | - | - | - | - | 0.6% 0.2% 0.2% 0.1% 4.7% | | | | |
| Rock035 | v3c | 0.09082 | 0.09020 | 0.08913 | 0.08903 | 0.13909 | 0.5% 0.2% 0.2% 0.1% 4.7% | 0.08275 | 23.55 dB | 0.04564 | 32.09 dB |
| Rock035 | rival | 0.09957 | 0.08776 | 0.08640 | 0.08638 | 0.12935 | 0.5% 0.2% 0.2% 0.1% 4.8% | 0.07923 | 23.89 dB | 0.05807 | 30.85 dB |
| Bark012 | uncompressed | - | - | - | - | - | 6.1% 0.5% 0.1% 0.1% 6.0% | | | | |
| Bark012 | v3c | 0.13604 | 0.11460 | 0.11778 | 0.11959 | 0.13396 | 5.6% 0.4% 0.0% 0.0% 5.8% | 0.10733 | 26.74 dB | 0.10082 | 31.30 dB |
| Bark012 | rival | 0.12263 | 0.10568 | 0.11345 | 0.11475 | 0.13814 | 6.0% 0.5% 0.1% 0.1% 5.7% | 0.09580 | 24.70 dB | 0.07804 | 28.05 dB |
| Bricks059 | uncompressed | - | - | - | - | - | 0.0% 0.0% 0.0% 0.0% 5.5% | | | | |
| Bricks059 | v3c | 0.05484 | 0.04756 | 0.04541 | 0.04527 | 0.09136 | 0.0% 0.0% 0.0% 0.0% 5.7% | 0.04852 | 30.80 dB | 0.06320 | 35.41 dB |
| Bricks059 | rival | 0.05739 | 0.04587 | 0.04419 | 0.04449 | 0.08933 | 0.0% 0.0% 0.0% 0.0% 5.8% | 0.04583 | 29.73 dB | 0.06595 | 33.23 dB |
