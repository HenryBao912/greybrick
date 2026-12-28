"""The arithmetic of P44, stage 0, on numbers that were known before it: the plan of 25 Dec and the two sizes that docs/unity-demo.md
computes from the formats (the sizes that Unity measured are larger: 47.0 and 129.3 MB)."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "experiments")]

import p44_astc_flip as p44  # noqa: E402

plan = 2.70 * p44.V3C_FILE                                             # ASTC at equal PSNR, held-out mean, as in the plan
assert p44.V == 2735616
assert [p44.break_even(plan, t) for t in (1256, 2512, 4586)] == [12, 23, 42]
assert p44.break_even(plan * 1.29 / 2.09) == 66
assert "%.2f %.2f" % (p44.ratio_at(32, plan), p44.ratio_at(64, plan)) == "1.21 1.61"
for tiles, computed in ((628, 43.6), (2512, 109.9)):                   # docs/unity-demo.md, eight v2 materials, MB
    assert abs((8 * p44.V + p44.cache_bytes(tiles)) / 1e6 - computed) < 0.7, tiles

for astc in (3.0e6, 4.1e6, 5.4e6, 6.6e6):                              # the break-even is the first number that holds
    n = p44.break_even(astc)
    assert p44.ratio_at(n, astc) > 1 >= p44.ratio_at(n - 1, astc)
assert p44.break_even(p44.V) is None and p44.word_of(None) == "STOP"
assert p44.word_of(32) == "GO" and p44.word_of(33) == "STOP"
assert sorted(s for t in ("color", "normal", "packed_la") for k in p44.PLACE[t] for s in k) == list(range(8))

rival = 4266238                                                        # the mean of the run, also found by both reviewers
assert p44.break_even(rival) == 58 and p44.most_tiles(32, rival) == 1400
assert p44.break_even(rival, 1400) == 32 and p44.break_even(rival, 1401) == 33
assert p44.depends("STOP", ["x"]) and not p44.depends("GO", ["x"]) and not p44.depends("STOP", [])

order, down = np.array([2, 0, 1]), np.array([2.0, 3.0, 1.0])           # a made-up search: mix 2, then 0 (the match), then stop
line = lambda k, e, **more: dict({"pos": k, "mix": int(order[k]), "down": float(down[order[k]]), "errors": e}, **more)  # noqa: E731
head = {"material": "made up", "score": 0.1}
good = [head, line(0, [0.3, 0.3]), line(1, [0.1] * 5, first=True, end="match")]
p44.check_saved(good, order, down, 1.5)
none = [head] + [line(k, [0.3, 0.3]) for k in range(2)] + [line(2, [0.3, 0.3], end="no match")]
p44.check_saved(none, order, down, 1.5)
bad = [[head, line(0, [0.1] * 5), good[2]],                            # an earlier match without its mark
       [head, line(0, [0.1, 0.1]), good[2]],                           # a mix that was left too early
       [head, good[2]],                                                # a mix is missing
       [head, line(0, [0.3, 0.3], end="no match")]]                    # it ended before all mixes were read
for k, found in enumerate(bad):
    try:
        p44.check_saved(found, order, down, 1.5)
    except AssertionError:
        continue
    raise SystemExit("bad search %d was accepted" % k)
print("test_p44: ok")
