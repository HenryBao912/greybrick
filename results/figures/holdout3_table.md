# The clean test of v3c and v3sc on the third held-out set, with v3 and v2: against RTXNTC and ASTC -exhaustive, full mip chain, 2048

Materials: the 30 picks of `textures/holdout3/selection.json`, drawn by `scripts/select_holdout3.py` before any run. No method had compressed them before their baselines, and codec A ran on them only after the arms and these rules were committed (RULE B and RULE C in `experiments/p31_v3c.py`). This report runs one time.

## v3c (4.672 chain bpp)

Primary, v3c minus RTXNTC (INT8 weights), level 0, mean of three seeds per material:

**median +1.25 dB, mean +1.13 dB, range -1.26 to +2.71 dB; above on 28, below on 2, level on 0 (of 30). The word of the rule: WIN.**

Second, the same difference at mip level 4: median +7.03 dB, mean +7.12 dB, range +4.41 to +11.83 dB; above on 30, below on 0, level on 0 (of 30).

Third, v3c minus v3 by mip level, median (mean): level 0 +0.00 (+0.01); level 1 +0.00 (+0.02); level 2 -0.33 (-0.37); level 3 -0.26 (-0.29); level 4 -0.59 (-0.57); level 5 -0.67 (-0.73).

## v3sc (4.660 chain bpp)

Primary, v3sc minus RTXNTC (INT8 weights), level 0, mean of three seeds per material:

**median +1.11 dB, mean +0.93 dB, range -1.80 to +2.70 dB; above on 26, below on 3, level on 1 (of 30). The word of the rule: WIN.**

Second, the same difference at mip level 4: median +6.96 dB, mean +7.12 dB, range +3.99 to +11.77 dB; above on 30, below on 0, level on 0 (of 30).

Third, v3sc minus v3 by mip level, median (mean): level 0 -0.15 (-0.20); level 1 -0.20 (-0.23); level 2 -0.33 (-0.37); level 3 -0.21 (-0.28); level 4 -0.49 (-0.57); level 5 -0.69 (-0.74).

v3sc minus v3c at level 0 (the price of the smaller decoder of levels 0 and 1): median -0.16 dB, mean -0.21 dB, range -0.78 to -0.03 dB.

## v3 (4.692 chain bpp): a second clean test

v3 minus RTXNTC (INT8), level 0: median +1.23 dB, mean +1.10 dB, range -1.28 to +2.69 dB; above on 27, below on 2, level on 1 (of 30). The word of the rule: WIN.
At mip level 4: median +7.54 dB, mean +7.66 dB, range +4.45 to +12.28 dB; above on 30, below on 0, level on 0 (of 30).

## Also reported

- v3c (4.672 chain bpp, seeds 0, 1, 2): levels 0 to 5 above the RTXNTC line: 170 of 180. Against ASTC at equal memory, level 0: median +4.78 dB, mean +4.92 dB, above ASTC on 30 of 30. ASTC memory for its level-0 quality: median 2.65x, mean 2.70x.
- v3sc (4.660 chain bpp, seeds 0, 1, 2): levels 0 to 5 above the RTXNTC line: 164 of 180. Against ASTC at equal memory, level 0: median +4.58 dB, mean +4.70 dB, above ASTC on 30 of 30. ASTC memory for its level-0 quality: median 2.59x, mean 2.64x.
- v3 (4.692 chain bpp, seeds 0, 1, 2): levels 0 to 5 above the RTXNTC line: 170 of 180. Against ASTC at equal memory, level 0: median +4.77 dB, mean +4.90 dB, above ASTC on 30 of 30. ASTC memory for its level-0 quality: median 2.64x, mean 2.69x.
- v2 (4.597 chain bpp, seeds 0): levels 0 to 5 above the RTXNTC line: 147 of 180. Against ASTC at equal memory, level 0: median +4.78 dB, mean +4.89 dB, above ASTC on 30 of 30. ASTC memory for its level-0 quality: median 2.72x, mean 2.74x.
- v3c minus RTXNTC (INT8) by mip level, median (mean): level 0 +1.25 (+1.13); level 1 +0.53 (+0.62); level 2 +1.86 (+1.97); level 3 +2.19 (+2.61); level 4 +7.03 (+7.12); level 5 +11.11 (+11.20).
- v3sc minus RTXNTC (INT8) by mip level, median (mean): level 0 +1.11 (+0.93); level 1 +0.50 (+0.38); level 2 +1.85 (+1.97); level 3 +2.22 (+2.63); level 4 +6.96 (+7.12); level 5 +11.17 (+11.21).
- v3 minus RTXNTC (INT8) by mip level, median (mean): level 0 +1.23 (+1.10); level 1 +0.51 (+0.59); level 2 +2.20 (+2.33); level 3 +2.39 (+2.87); level 4 +7.54 (+7.66); level 5 +11.51 (+11.91).
- v2 minus RTXNTC (INT8) by mip level, median (mean), seed 0 only: level 0 +1.28 (+1.18); level 1 +0.67 (+0.69); level 2 +1.73 (+1.94); level 3 +2.08 (+2.60); level 4 -1.45 (-1.03); level 5 +5.00 (+5.08).
- v3 (mean of three seeds) minus v2 (seed 0) by mip level, median (mean): level 0 +0.02 (+0.01); level 1 -0.00 (-0.03); level 2 +0.42 (+0.43); level 3 +0.38 (+0.38); level 4 +8.68 (+8.78); level 5 +6.88 (+6.93).
- Scored from files: yes, every run. Trained on: cuda:0, torch 2.15.0+cu132.

## Per material: level 0 minus RTXNTC (INT8), and mip level 4 in brackets

| material | kind | v3c | v3sc | v3 | v2 | v3c minus v3, level 0 | v3sc minus v3, level 0 |
|---|---|---|---|---|---|---|---|
| Ground092B | Ground | +0.69 (+5.64) | +0.59 (+5.76) | +0.67 (+6.05) | +0.77 (-2.28) | +0.00 | -0.11 |
| WoodSiding003 | WoodSiding | +0.62 (+7.74) | +0.52 (+7.79) | +0.60 (+8.42) | +0.57 (+0.40) | -0.00 | -0.12 |
| Ground076 | Ground | +1.27 (+6.63) | +1.19 (+6.69) | +1.25 (+7.40) | +1.31 (-2.35) | +0.00 | -0.10 |
| Planks029S | Planks | +0.66 (+9.54) | +0.34 (+9.48) | +0.66 (+10.15) | +0.62 (+3.40) | -0.02 | -0.35 |
| Gravel010 | Gravel | +1.36 (+7.79) | +1.21 (+7.82) | +1.33 (+8.28) | +1.35 (-2.64) | +0.00 | -0.16 |
| Bricks047 | Bricks | +1.83 (+5.29) | +1.71 (+5.30) | +1.80 (+6.05) | +1.89 (-2.94) | +0.00 | -0.13 |
| Rocks024L | Rocks | +0.73 (+5.55) | +0.53 (+5.55) | +0.71 (+5.91) | +0.81 (-5.34) | -0.00 | -0.21 |
| Snow006 | Snow | +2.71 (+7.80) | +2.70 (+7.67) | +2.69 (+8.34) | +2.80 (-0.33) | -0.00 | -0.04 |
| WoodFloor066A | WoodFloor | +1.23 (+5.23) | +1.08 (+5.26) | +1.21 (+5.52) | +1.24 (-1.67) | -0.00 | -0.16 |
| Grass005 | Grass | +1.48 (+7.84) | +1.37 (+7.81) | +1.46 (+8.02) | +1.52 (+0.23) | +0.00 | -0.12 |
| Ground015 | Ground | +1.65 (+8.04) | +1.46 (+8.19) | +1.62 (+8.66) | +1.88 (-0.27) | +0.00 | -0.21 |
| Concrete010 | Concrete | +1.56 (+6.55) | +1.22 (+6.71) | +1.56 (+7.12) | +1.59 (-1.22) | -0.00 | -0.36 |
| Snow011 | Snow | +1.81 (+6.39) | +1.68 (+6.28) | +1.78 (+6.69) | +1.91 (-3.17) | +0.00 | -0.14 |
| Tiles092 | Tiles | +1.53 (+6.32) | +1.39 (+6.38) | +1.51 (+6.72) | +1.58 (-3.61) | +0.00 | -0.15 |
| PavingStones108 | PavingStones | +1.61 (+6.97) | +1.48 (+7.25) | +1.60 (+7.41) | +1.65 (+0.04) | -0.00 | -0.15 |
| Planks028 | Planks | +0.73 (+5.60) | +0.48 (+5.76) | +0.71 (+6.16) | +0.84 (-0.00) | +0.01 | -0.26 |
| MetalPlates013 | MetalPlates | +0.73 (+4.41) | +0.51 (+3.99) | +0.73 (+4.45) | +0.85 (-5.51) | -0.01 | -0.24 |
| PaintedMetal013 | PaintedMetal | +1.41 (+7.95) | +1.28 (+7.90) | +1.39 (+8.42) | +1.44 (-0.73) | +0.00 | -0.13 |
| PavingStones080 | PavingStones | +1.32 (+6.01) | +1.14 (+6.23) | +1.29 (+6.77) | +1.36 (-3.00) | +0.01 | -0.18 |
| Gravel008 | Gravel | +0.82 (+7.35) | +0.66 (+7.20) | +0.79 (+7.98) | +0.85 (-2.79) | +0.01 | -0.16 |
| Ground095A | Ground | +0.28 (+5.34) | +0.17 (+5.48) | +0.26 (+5.73) | +0.27 (-2.06) | +0.00 | -0.11 |
| PaintedWood006C | PaintedWood | +1.89 (+5.51) | +1.77 (+5.90) | +1.87 (+6.15) | +1.94 (-0.87) | -0.00 | -0.13 |
| Carpet011 | Carpet | +2.18 (+11.83) | +1.96 (+11.77) | +2.14 (+12.02) | +2.29 (+1.16) | +0.01 | -0.23 |
| WoodFloor007 | WoodFloor | +0.98 (+7.12) | +0.88 (+7.03) | +0.96 (+7.93) | +1.04 (+0.84) | -0.00 | -0.11 |
| Wicker011B | Wicker | -1.26 (+9.68) | -1.80 (+9.57) | -1.28 (+10.67) | -1.30 (+3.08) | +0.00 | -0.55 |
| TactilePaving004 | TactilePaving | -0.21 (+7.86) | -0.63 (+7.80) | -0.21 (+8.80) | -0.20 (+2.88) | -0.01 | -0.44 |
| Ground030 | Ground | +1.69 (+7.09) | +1.61 (+6.88) | +1.65 (+7.67) | +1.78 (-1.79) | +0.01 | -0.09 |
| Bricks082C | Bricks | +1.00 (+5.62) | +0.86 (+5.76) | +0.98 (+6.20) | +1.12 (-2.26) | -0.00 | -0.15 |
| Tiles105 | Tiles | +0.50 (+11.43) | -0.26 (+10.96) | +0.13 (+12.28) | +0.48 (+5.29) | +0.36 | -0.42 |
| Concrete011 | Concrete | +1.11 (+7.34) | +0.81 (+7.42) | +1.10 (+7.94) | +1.12 (-3.30) | -0.00 | -0.31 |

Runs: v3c c0536 to c0833; v3sc c0537 to c0834; v3 c0538 to c0835; v2 c0539 to c0655.
What is not equal between the methods: codec A has three seeds (v2 one) and RTXNTC has one; RTXNTC's training is its default; the RTXNTC value at codec A's memory is a straight line between two measured rates, not a run. On another GPU, RTXNTC with the same seed differed by up to 0.4 dB at level 0 and 1.5 dB at levels 4 and 5 (results/rtxntc_int8_runs_pod.jsonl).
