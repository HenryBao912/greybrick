"""The arithmetic of P44, stage 0, on numbers that were known before it: the plan of 25 Dec and the two sizes measured in Unity."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "experiments")]

import p44_astc_flip as p44  # noqa: E402

plan = 2.70 * p44.V3C_FILE                                             # ASTC at equal PSNR, held-out mean, as in the plan
assert p44.V == 2735616
assert [p44.break_even(plan, t) for t in (1256, 2512, 4586)] == [12, 23, 42]
assert p44.break_even(plan * 1.29 / 2.09) == 66
assert "%.2f %.2f" % (p44.ratio_at(32, plan), p44.ratio_at(64, plan)) == "1.21 1.61"
for tiles, measured in ((628, 43.6), (2512, 109.9)):                   # docs/unity-demo.md, eight v2 materials, MB
    assert abs((8 * p44.V + p44.cache_bytes(tiles)) / 1e6 - measured) < 0.7, tiles

for astc in (3.0e6, 4.1e6, 5.4e6, 6.6e6):                              # the break-even is the first number that holds
    n = p44.break_even(astc)
    assert p44.ratio_at(n, astc) > 1 >= p44.ratio_at(n - 1, astc)
assert p44.break_even(p44.V) is None and p44.word_of(None) == "STOP"
assert p44.word_of(32) == "GO" and p44.word_of(33) == "STOP"
assert sorted(s for t in ("color", "normal", "packed_la") for k in p44.PLACE[t] for s in k) == list(range(8))
print("test_p44: ok")
