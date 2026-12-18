# More training weight on the normal and on roughness (P41)

The score is the mean FLIP of five lit cases at level 0 (`experiments/p39_flip.py`), lower is better. The rule: `experiments/p41_map_weights.py`.

| material | weights | record | score | against w1 | case 1 | case 2 | case 3 | case 4 | case 5 | bpp | PSNR all | color | normal | roughness | AO | normal angle | PSNR of levels 1 to 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Woodfloor051 | w1 | r2573 | 0.02695 | +0.0% | 0.01805 | 0.01425 | 0.01507 | 0.01529 | 0.07211 | 4.672 | 46.82 | 44.80 | 49.20 | 45.78 | 53.37 | 0.56 deg | 48.87 50.70 53.83 58.22 61.37 |
| Woodfloor051 | n2 | r2576 | 0.02594 | -3.8% | 0.01793 | 0.01401 | 0.01431 | 0.01450 | 0.06894 | 4.672 | 46.73 | 44.38 | 50.50 | 45.39 | 53.21 | 0.47 deg | 48.82 50.58 54.06 57.91 60.56 |
| Woodfloor051 | nr2 | r2574 | 0.02485 | -7.8% | 0.01807 | 0.01412 | 0.01449 | 0.01466 | 0.06289 | 4.672 | 46.69 | 43.96 | 50.40 | 47.22 | 53.40 | 0.48 deg | 48.88 50.18 53.54 57.73 59.67 |
| Rock035 | w1 | r2376 | 0.09962 | +0.0% | 0.09068 | 0.09012 | 0.08932 | 0.08894 | 0.13901 | 4.672 | 32.10 | 34.72 | 29.32 | 35.39 | 39.24 | 5.79 deg | 35.00 34.15 38.70 46.64 48.84 |
| Rock035 | n2 | r2577 | 0.10354 | +3.9% | 0.09835 | 0.09317 | 0.09206 | 0.09254 | 0.14160 | 4.672 | 31.82 | 33.02 | 29.71 | 34.33 | 37.31 | 5.53 deg | 34.27 33.79 38.05 46.07 48.03 |
| Rock035 | nr2 | r2575 | 0.10258 | +3.0% | 0.09725 | 0.09288 | 0.09174 | 0.09191 | 0.13914 | 4.672 | 31.90 | 33.12 | 29.67 | 35.51 | 37.30 | 5.55 deg | 34.65 33.77 38.18 46.05 48.03 |

The check: w1 of WoodFloor051 is -0.01 dB from the record p0020 of P36c (the limit is 0.15 dB): passed.

## The rule

The line on WoodFloor051 is 0.02421, the best Basis score at equal download (P39).

- n2: WoodFloor051 0.02594 (-3.8%), Rock035 +3.9%. **NO**
- nr2: WoodFloor051 0.02485 (-7.8%), Rock035 +3.0%. **NO**
