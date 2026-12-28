# How many cache tiles a view wants with 32 materials in the scene (P46)

Geometry only, still views, seed 0. The scenes, the rule and the check against Unity: `experiments/p46_tile_need.py`.

**The word of the rule: FAILS.** The limit is 2,656 tiles: at 32 materials, the largest cache in one texture that still needs less memory than ASTC (P45).

| screen and scene | views | median | need (95th percentile) | 99th percentile | most | views that the limit holds | materials in view, median | break-even with a cache of the need |
|---|---|---|---|---|---|---|---|---|
| 1920x1080 walls | 1000 | 1502 | 2743 | 2890 | 3035 | 93.8% | 12 | 33 |
| 1920x1080 room | 1000 | 1095 | 1450 | 1658 | 2090 | 100.0% | 9 | 19 |
| 1920x1080 boxes | 1000 | 406 | 673 | 904 | 1112 | 100.0% | 18 | 10 |
| 2560x1440 walls | 200 | 2168 | 4774 | 5054 | 5193 | 66.5% | 9 | 56 |
| 2560x1440 room | 200 | 1760 | 2413 | 2923 | 3395 | 98.0% | 9 | 29 |
| 2560x1440 boxes | 200 | 690 | 1154 | 1442 | 1636 | 100.0% | 18 | 15 |
| 3840x2160 walls | 200 | 4379 | 9401 | 11042 | 11450 | 26.0% | 9 | 109 |
| 3840x2160 room | 200 | 2948 | 4736 | 6136 | 6282 | 41.0% | 9 | 56 |
| 3840x2160 boxes | 200 | 1452 | 2343 | 2525 | 2996 | 99.5% | 18 | 29 |
