# The clean test of v3 on the second held-out set: v3, v3s and v2 against RTXNTC and ASTC -exhaustive, full mip chain, 2048

Materials: the 30 picks of `textures/holdout2/selection.json`, drawn by `scripts/select_holdout2.py` before any run. No method had compressed them before their baselines (P28), and codec A ran on them only after v3 and v3s were frozen and these rules were committed (RULE 2 and RULE 2B in `experiments/p29_v3.py`). This report runs one time.

## The primary outcome (RULE 2)

v3 (arm A) minus RTXNTC (INT8 weights), level 0, at 4.692 chain bpp, mean of three seeds per material:

**median +1.20 dB, mean +1.02 dB, range -1.59 to +2.61 dB; above on 25, below on 4, level on 1 (of 30). The word of the rule: WIN.**

## The second outcome: mip level 4

The same difference at mip level 4: median +6.75 dB, mean +7.15 dB, range +3.17 to +17.89 dB; above on 30, below on 0, level on 0 (of 30).

## Arm B (RULE 2B)

v3s (arm B) minus v3 (arm A), level 0 (the price of the cheaper decoder of levels 0 and 1): median -0.19 dB, mean -0.24 dB, range -0.69 to -0.05 dB.
v3s (arm B) minus RTXNTC (INT8), level 0, at 4.680 chain bpp: median +1.03 dB, mean +0.79 dB, range -2.05 to +2.17 dB; above on 24, below on 4, level on 2 (of 30). The word of the rule: WIN.
At mip level 4: median +6.75 dB, mean +7.13 dB, range +1.36 to +17.28 dB; above on 30, below on 0, level on 0 (of 30).

## Also reported

- v3 (arm A) (4.692 chain bpp, seeds 0, 1, 2): levels 0 to 5 above the RTXNTC line: 166 of 180. Against ASTC at equal memory, level 0: median +4.88 dB, mean +4.86 dB, above ASTC on 30 of 30. ASTC memory for its level-0 quality: median 2.60x, mean 2.65x.
- v3s (arm B) (4.680 chain bpp, seeds 0, 1, 2): levels 0 to 5 above the RTXNTC line: 162 of 180. Against ASTC at equal memory, level 0: median +4.74 dB, mean +4.62 dB, above ASTC on 30 of 30. ASTC memory for its level-0 quality: median 2.40x, mean 2.54x.
- v2 (4.597 chain bpp, seeds 0): levels 0 to 5 above the RTXNTC line: 139 of 180. Against ASTC at equal memory, level 0: median +4.85 dB, mean +4.83 dB, above ASTC on 30 of 30. ASTC memory for its level-0 quality: median 2.65x, mean 2.69x.
- v2 minus RTXNTC (INT8), level 0, seed 0 only: median +1.27 dB, mean +1.08 dB, range -1.56 to +2.61 dB; above on 25, below on 5, level on 0 (of 30).
- v3 (arm A) minus RTXNTC (INT8) by mip level, median (mean): level 0 +1.20 (+1.02); level 1 +0.34 (+0.34); level 2 +1.84 (+1.96); level 3 +3.00 (+2.99); level 4 +6.75 (+7.15); level 5 +11.24 (+11.77).
- v3 (arm A) (mean of three seeds) minus v2 (seed 0) by mip level, median (mean): level 0 +0.02 (+0.03); level 1 +0.01 (+0.04); level 2 +0.41 (+0.47); level 3 +0.35 (+0.39); level 4 +8.39 (+8.09); level 5 +6.31 (+6.56).
- Scored from files: yes, every run. Trained on: cuda:0, torch 2.15.0+cu132.

## Per material

| material | kind | v3 level 0 | seed spread | v3 minus RTXNTC, level 0 | level 4 | v3s minus RTXNTC, level 0 | v3s minus v3, level 0 | v2 minus RTXNTC, level 0 (seed 0) | v3 over ASTC | ASTC memory for v3's quality |
|---|---|---|---|---|---|---|---|---|---|---|
| Asphalt022 | Asphalt | 32.83 | 0.02 | +1.83 | +9.17 | +1.74 | -0.10 | +1.93 | +5.49 | 2.84x |
| Wood040 | Wood | 40.25 | 0.01 | +1.10 | +8.12 | +0.98 | -0.13 | +1.18 | +5.54 | 2.73x |
| Fabric082C | Fabric | 53.40 | 0.07 | +0.19 | +3.17 | +0.14 | -0.06 | -0.27 | +5.98 | 3.17x |
| WoodFloor059 | WoodFloor | 43.41 | 0.12 | -1.04 | +6.32 | -1.52 | -0.49 | -0.89 | +2.07 | 1.64x |
| Concrete007 | Concrete | 42.48 | 0.02 | +1.54 | +5.94 | +1.22 | -0.32 | +1.62 | +4.15 | 2.60x |
| Planks023B | Planks | 40.97 | 0.03 | +0.54 | +6.52 | +0.28 | -0.27 | +0.56 | +2.96 | 2.15x |
| Planks023C | Planks | 40.82 | 0.06 | +0.78 | +6.11 | +0.63 | -0.16 | +0.89 | +3.07 | 2.31x |
| PavingStones068 | PavingStones | 33.82 | 0.12 | +1.18 | +6.17 | +1.04 | -0.16 | +1.24 | +4.48 | 2.46x |
| PavingStones027 | PavingStones | 33.68 | 0.07 | +1.09 | +8.09 | +0.86 | -0.24 | +1.14 | +5.25 | 2.60x |
| Rock053 | Rock | 31.93 | 0.03 | +1.52 | +6.15 | +1.45 | -0.09 | +1.65 | +4.58 | 2.28x |
| Ground041 | Ground | 28.07 | 0.02 | +1.24 | +5.86 | +1.10 | -0.15 | +1.35 | +4.13 | 2.28x |
| Gravel028 | Gravel | 27.66 | 0.06 | +1.22 | +9.14 | +1.01 | -0.22 | +1.29 | +5.47 | 2.60x |
| Tiles093 | Tiles | 32.58 | 0.07 | +1.76 | +6.92 | +1.70 | -0.08 | +1.85 | +5.09 | 2.39x |
| WoodFloor026 | WoodFloor | 43.77 | 0.03 | +0.26 | +7.53 | -0.14 | -0.41 | +0.30 | +4.26 | 2.28x |
| PavingStones016 | PavingStones | 36.16 | 0.02 | +1.33 | +6.03 | +1.15 | -0.19 | +1.49 | +5.74 | 3.49x |
| WoodFloor021 | WoodFloor | 44.85 | 0.11 | -0.72 | +6.71 | -1.40 | -0.69 | -0.85 | +3.63 | 1.84x |
| Asphalt029B | Asphalt | 34.31 | 0.02 | +2.21 | +8.20 | +2.17 | -0.05 | +2.36 | +6.59 | 2.89x |
| Bricks061 | Bricks | 36.25 | 0.07 | +0.92 | +6.80 | +0.71 | -0.23 | +1.04 | +3.64 | 2.24x |
| PavingStones009 | PavingStones | 36.58 | 0.08 | +0.99 | +5.27 | +0.75 | -0.25 | +1.17 | +5.51 | 2.84x |
| Ground047 | Ground | 29.96 | 0.06 | +1.90 | +8.38 | +1.79 | -0.12 | +1.97 | +5.93 | 2.84x |
| Bamboo002B | Bamboo | 43.48 | 0.07 | -1.59 | +6.25 | -2.05 | -0.47 | -1.56 | +2.30 | 1.79x |
| RoofingTiles014D | RoofingTiles | 33.78 | 0.06 | +1.00 | +5.04 | +0.77 | -0.24 | +1.04 | +3.99 | 2.36x |
| PaintedMetal008 | PaintedMetal | 34.54 | 0.04 | +1.80 | +7.58 | +1.66 | -0.16 | +1.90 | +5.89 | 3.29x |
| PavingStones044 | PavingStones | 32.16 | 0.01 | +1.38 | +7.03 | +1.20 | -0.19 | +1.43 | +5.01 | 2.60x |
| PavingStones019 | PavingStones | 37.24 | 0.02 | +1.70 | +8.29 | +1.63 | -0.09 | +1.76 | +4.75 | 2.60x |
| Fabric056 | Fabric | 43.72 | 0.18 | +2.61 | +17.89 | +2.10 | -0.52 | +2.61 | +11.81 | 5.56x |
| Ground092C | Ground | 40.00 | 0.06 | +0.69 | +5.66 | +0.52 | -0.18 | +0.80 | +3.34 | 2.28x |
| Leather035D | Leather | 39.61 | 0.07 | +2.03 | +7.94 | +1.92 | -0.13 | +2.15 | +7.10 | 3.54x |
| WoodFloor038 | WoodFloor | 46.83 | 0.12 | +1.82 | +7.44 | +1.42 | -0.42 | +1.91 | +6.15 | 3.49x |
| Bamboo001A | Bamboo | 43.22 | 0.12 | -0.72 | +4.83 | -1.23 | -0.52 | -0.72 | +1.91 | 1.56x |

Runs: v3 c0302 to c0510; v3s c0303 to c0511; v2 c0304 to c0391.
What is not equal between the methods: codec A has three seeds (v2 one) and RTXNTC has one; RTXNTC's training is its default; the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run.
