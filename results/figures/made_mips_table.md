THE WORD (filter stored): NO. With the filter light (gain_each): NO.

# P43: mip levels made from the decoded level 0 against the levels of the file

Gain: PSNR of the made level minus PSNR of the own level, over the eight channels, in dB. Above 0: the made level is
better. A star marks a gain below -1.0 dB. The rule: experiments/p43_mips.py.

## Filter stored (the rule)

| level | median dB | smallest | largest | made better | exact, left out |
|---|---:|---:|---:|---:|---:|
| 1 | +1.48 | +1.13 | +2.93 | 8 of 8 | 0 |
| 2 | +5.27 | +1.99 | +7.53 | 8 of 8 | 0 |
| 3 | +4.82 | +0.74 | +6.50 | 8 of 8 | 0 |
| 4 | +1.39 | -2.26* | +4.79 | 5 of 8 | 0 |
| 5 | +1.96 | -4.29* | +4.83 | 5 of 8 | 0 |

Levels with a median not above 0.5 dB: none.
Material and level below -1.0 dB: Woodfloor051 level 4 (-2.2641 dB), Woodfloor051 level 5 (-4.2901 dB), Fabric061 level 4 (-2.1983 dB), Fabric061 level 5 (-3.2751 dB).

### Each material

| material | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|---:|
| Hutong wall | +1.48 | +7.19 | +6.50 | +1.46 | +2.24 |
| Tiles101 | +2.93 | +4.24 | +4.45 | +3.91 | +2.97 |
| Ground054 | +1.13 | +4.00 | +2.86 | -0.18 | -0.32 |
| Woodfloor051 | +1.39 | +1.99 | +0.74 | -2.26* | -4.29* |
| Fabric061 | +2.07 | +3.37 | +1.88 | -2.20* | -3.28* |
| Rock035 | +1.53 | +6.76 | +5.78 | +1.32 | +1.68 |
| Bark012 | +1.47 | +7.53 | +5.74 | +2.59 | +3.08 |
| Bricks059 | +1.40 | +6.31 | +5.19 | +4.79 | +4.83 |

### PSNR: own / made, dB

| material | level 0 (own) | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|---:|---:|
| Hutong wall | 34.92 | 37.99 / 39.47 | 37.01 / 44.20 | 41.53 / 48.02 | 49.65 / 51.11 | 50.98 / 53.22 |
| Tiles101 | 42.79 | 43.88 / 46.81 | 46.45 / 50.69 | 49.10 / 53.55 | 51.30 / 55.21 | 53.26 / 56.24 |
| Ground054 | 32.11 | 36.58 / 37.70 | 39.18 / 43.18 | 44.26 / 47.13 | 50.05 / 49.87 | 52.01 / 51.69 |
| Woodfloor051 | 46.83 | 48.85 / 50.25 | 50.58 / 52.57 | 53.72 / 54.46 | 58.14 / 55.87 | 60.92 / 56.63 |
| Fabric061 | 35.21 | 38.21 / 40.27 | 41.79 / 45.16 | 46.96 / 48.84 | 53.48 / 51.28 | 56.34 / 53.07 |
| Rock035 | 32.09 | 34.97 / 36.49 | 34.08 / 40.84 | 38.81 / 44.59 | 46.53 / 47.85 | 48.65 / 50.34 |
| Bark012 | 31.30 | 34.16 / 35.63 | 32.09 / 39.62 | 37.45 / 43.19 | 43.86 / 46.46 | 46.25 / 49.33 |
| Bricks059 | 35.41 | 38.19 / 39.59 | 37.21 / 43.52 | 41.90 / 47.09 | 45.42 / 50.21 | 47.63 / 52.46 |

### Gain of each map (PSNR of made minus own, dB)

| map | level | median | smallest | material of the smallest | exact, left out |
|---|---:|---:|---:|---:|---:|
| color | 1 | +1.07 | +0.55 | Ground054 | 0 |
| color | 2 | +4.32 | +0.85 | Fabric061 | 0 |
| color | 3 | +4.29 | +0.31 | Fabric061 | 0 |
| color | 4 | +1.16 | -1.68* | Woodfloor051 | 0 |
| color | 5 | +1.14 | -2.82* | Woodfloor051 | 0 |
| normal | 1 | +2.01 | +1.64 | Rock035 | 0 |
| normal | 2 | +6.37 | +1.62 | Woodfloor051 | 0 |
| normal | 3 | +5.02 | +1.42 | Woodfloor051 | 0 |
| normal | 4 | +2.25 | -1.22* | Woodfloor051 | 0 |
| normal | 5 | +3.11 | -3.97* | Woodfloor051 | 0 |
| roughness | 1 | +1.51 | +0.57 | Hutong wall | 0 |
| roughness | 2 | +4.93 | +0.09 | Fabric061 | 0 |
| roughness | 3 | +4.80 | -1.38* | Fabric061 | 0 |
| roughness | 4 | +0.96 | -6.92* | Fabric061 | 0 |
| roughness | 5 | +0.71 | -8.43* | Fabric061 | 0 |
| ao | 1 | +1.40 | +0.41 | Ground054 | 0 |
| ao | 2 | +4.08 | +1.24 | Tiles101 | 0 |
| ao | 3 | +3.21 | +1.56 | Ground054 | 0 |
| ao | 4 | +2.53 | -4.43* | Woodfloor051 | 0 |
| ao | 5 | +1.90 | -9.17* | Woodfloor051 | 0 |

### Mean normal angle in degrees: own / made (smaller is better)

| material | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|---:|
| Hutong wall | 2.26 / 1.83 | 2.34 / 1.06 | 1.45 / 0.64 | 0.45 / 0.40 | 0.39 / 0.26 |
| Tiles101 | 0.70 / 0.51 | 0.68 / 0.36 | 0.47 / 0.26 | 0.32 / 0.21 | 0.19 / 0.17 |
| Ground054 | 2.76 / 2.21 | 2.19 / 0.97 | 0.94 / 0.54 | 0.47 / 0.33 | 0.37 / 0.22 |
| Woodfloor051 | 0.49 / 0.39 | 0.36 / 0.28 | 0.23 / 0.17 | 0.07 / 0.10 | 0.03 / 0.07 |
| Fabric061 | 2.29 / 1.72 | 1.52 / 0.82 | 0.81 / 0.46 | 0.25 / 0.28 | 0.13 / 0.20 |
| Rock035 | 3.88 / 3.22 | 3.84 / 1.82 | 2.14 / 1.09 | 0.85 / 0.66 | 0.67 / 0.41 |
| Bark012 | 3.77 / 2.95 | 4.74 / 1.72 | 2.19 / 1.02 | 0.84 / 0.60 | 0.65 / 0.37 |
| Bricks059 | 1.86 / 1.49 | 2.02 / 0.92 | 1.17 / 0.58 | 0.71 / 0.38 | 0.53 / 0.26 |

### The cells below -1.0 dB

| material | level | gain | worst map (dB) | map that adds the most squared error |
|---|---:|---:|---:|---:|
| Woodfloor051 | 4 | -2.26* | roughness -4.95* | color |
| Woodfloor051 | 5 | -4.29* | ao -9.17* | color |
| Fabric061 | 4 | -2.20* | roughness -6.92* | roughness |
| Fabric061 | 5 | -3.28* | roughness -8.43* | roughness |

## Mips 2 to 5 made from the decoded level 1 (filter stored)

Gain against the own level:

| level | median dB | smallest | largest | made better | exact, left out |
|---|---:|---:|---:|---:|---:|
| 2 | +4.20 | +1.03 | +6.42 | 8 of 8 | 0 |
| 3 | +3.41 | +0.02 | +5.62 | 8 of 8 | 0 |
| 4 | +0.66 | -2.99* | +4.01 | 5 of 8 | 0 |
| 5 | +1.32 | -4.67* | +4.23 | 5 of 8 | 0 |

| material | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|
| Hutong wall | +5.98 | +5.62 | +0.86 | +1.78 |
| Tiles101 | +1.72 | +2.55 | +2.53 | +2.09 |
| Ground054 | +3.23 | +2.35 | -0.45 | -0.45 |
| Woodfloor051 | +1.03 | +0.02 | -2.77* | -4.67* |
| Fabric061 | +1.60 | +0.65 | -2.99* | -3.78* |
| Rock035 | +5.51 | +4.77 | +0.46 | +0.87 |
| Bark012 | +6.42 | +4.89 | +1.99 | +2.70 |
| Bricks059 | +5.16 | +4.28 | +4.01 | +4.23 |

Made from level 1 minus made from level 0, dB:

| material | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|
| Hutong wall | -1.22 | -0.87 | -0.60 | -0.47 |
| Tiles101 | -2.52 | -1.90 | -1.38 | -0.88 |
| Ground054 | -0.76 | -0.51 | -0.26 | -0.13 |
| Woodfloor051 | -0.96 | -0.72 | -0.51 | -0.38 |
| Fabric061 | -1.77 | -1.24 | -0.79 | -0.51 |
| Rock035 | -1.25 | -1.02 | -0.86 | -0.82 |
| Bark012 | -1.11 | -0.85 | -0.61 | -0.39 |
| Bricks059 | -1.15 | -0.91 | -0.78 | -0.61 |

## Filter light, gain_each: made (light) against the light reference, minus own against the stored reference

| level | median dB | smallest | largest | made better | exact, left out |
|---|---:|---:|---:|---:|---:|
| 1 | +1.47 | +1.11 | +2.87 | 8 of 8 | 0 |
| 2 | +5.25 | +2.00 | +7.51 | 8 of 8 | 0 |
| 3 | +4.95 | +0.33 | +6.60 | 8 of 8 | 0 |
| 4 | +1.41 | -2.91* | +4.83 | 5 of 8 | 0 |
| 5 | +1.93 | -4.30* | +4.80 | 5 of 8 | 0 |

| material | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|---:|
| Hutong wall | +1.49 | +7.24 | +6.60 | +1.58 | +2.25 |
| Tiles101 | +2.87 | +4.22 | +4.73 | +4.28 | +3.30 |
| Ground054 | +1.11 | +4.01 | +2.90 | -0.15 | -0.31 |
| Woodfloor051 | +1.46 | +2.00 | +0.33 | -2.91* | -4.30* |
| Fabric061 | +2.07 | +3.39 | +1.96 | -2.20* | -3.30* |
| Rock035 | +1.48 | +6.67 | +5.66 | +1.24 | +1.61 |
| Bark012 | +1.45 | +7.51 | +5.81 | +2.75 | +3.32 |
| Bricks059 | +1.38 | +6.28 | +5.18 | +4.83 | +4.80 |

## Filter light, gain_light: both against the light reference. Not fair to the file

| level | median dB | smallest | largest | made better | exact, left out |
|---|---:|---:|---:|---:|---:|
| 1 | +1.59 | +1.20 | +9.67 | 8 of 8 | 0 |
| 2 | +6.81 | +2.82 | +19.09 | 8 of 8 | 0 |
| 3 | +6.63 | +2.65 | +25.71 | 8 of 8 | 0 |
| 4 | +6.88 | +2.62 | +28.36 | 8 of 8 | 0 |
| 5 | +10.70 | +3.87 | +29.91 | 8 of 8 | 0 |

| material | level 1 | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|---:|
| Hutong wall | +1.51 | +7.29 | +6.85 | +4.01 | +6.09 |
| Tiles101 | +9.67 | +19.09 | +25.71 | +28.36 | +29.91 |
| Ground054 | +1.20 | +4.30 | +3.70 | +2.62 | +3.87 |
| Woodfloor051 | +1.59 | +2.82 | +2.65 | +3.29 | +4.96 |
| Fabric061 | +2.28 | +4.40 | +5.59 | +6.17 | +15.10 |
| Rock035 | +1.59 | +7.10 | +7.37 | +8.06 | +11.09 |
| Bark012 | +1.63 | +7.81 | +7.17 | +7.59 | +10.31 |
| Bricks059 | +1.48 | +6.51 | +6.41 | +9.66 | +15.80 |

## Levels 6 to 11 (32 texels on a side and smaller), filter stored

| level | median dB | smallest | largest | made better | exact, left out |
|---|---:|---:|---:|---:|---:|
| 6 | +3.11 | -3.69* | +8.28 | 6 of 8 | 0 |
| 7 | +2.64 | -5.95* | +6.54 | 6 of 8 | 0 |
| 8 | -0.07 | -9.24* | +5.26 | 4 of 8 | 0 |
| 9 | +0.00 | -3.80* | +3.01 | 3 of 7 | 1 |
| 10 | +3.98 | -0.97 | +4.77 | 2 of 3 | 5 |
| 11 | exact | exact | exact | - | 8 |

| material | level 6 | level 7 | level 8 | level 9 | level 10 | level 11 |
|---|---:|---:|---:|---:|---:|---:|
| Hutong wall | +3.42 | +2.57 | -0.50 | -1.46* | exact | exact |
| Tiles101 | +4.07 | +2.71 | +0.35 | -0.32 | +4.77 | exact |
| Ground054 | +0.99 | +0.31 | -1.00 | +0.00 | exact | exact |
| Woodfloor051 | -2.61* | -5.95* | -9.24* | exact | exact | exact |
| Fabric061 | -3.69* | -3.99* | -2.70* | -3.80* | exact | exact |
| Rock035 | +3.14 | +3.42 | +2.70 | +0.17 | -0.97 | exact |
| Bark012 | +3.07 | +2.89 | +2.24 | +1.25 | +3.98 | exact |
| Bricks059 | +8.28 | +6.54 | +5.26 | +3.01 | exact | exact |

## What this test does not say

- These are the eight development materials. The recipe was developed on them.
- One seed.
- The medians of the filter stored were seen before this test (the note of 15 December). They are no new evidence.
- Quality is PSNR on the stored 8-bit values. No rendered picture is compared.
- RTXNTC did not get the same treatment here. So no line may say that made levels are an advantage of v3c over it.
- The cost of making the levels is not here. It is in scripts/p43_cost.py.
