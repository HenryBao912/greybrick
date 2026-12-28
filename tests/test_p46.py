"""P46: the tile count of a view against numbers that can be made by hand, and the scenes."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "experiments")]

import p46_tile_need as p46  # noqa: E402

squares, at = p46.unity_scene("walls", 8)                              # 4 whole walls of 16x16 + 8x8 tiles, 4 cut ones of 13x16 + 7x8
assert len(p46.wanted(squares, at(0))[0]) == 4 * 320 + 4 * (13 * 16 + 7 * 8) == 2336
one = [p46.square((0, 0, 0), p46.X, -p46.Y, 1, 0)]                     # one texel for each pixel at 1080 rows: 2048 texels = 2 m
z = 1080 / 1024 / 2 / np.tan(np.radians(30))
tiles, seen = p46.wanted(one, p46.camera((0, 0, -z * 1.0001)), parity=0)
levels = np.bincount((tiles >> 10) & 7)
assert seen == 1 and levels[0] > 0 and set(np.nonzero(levels)[0]) <= {0, 1}, levels
behind = squares + [p46.square((0, 0, -1), p46.X, -p46.Y, 9, 9)]       # a surface in front hides all others
assert p46.wanted(behind, at(0))[1] == 1
assert p46.wanted(squares, p46.camera((0, 0, -3.46), yaw=180))[1] == 0  # nothing behind the camera

for scene in p46.SCENES:
    views = [p46.view_of(scene, k) for k in range(6)]
    assert all(len({s[4] for s in squares}) == 32 for squares, _ in views), scene
    assert np.array_equal(views[1][1][0], p46.view_of(scene, 1)[1][0]), "a view must be the same each time"
squares, _ = p46.view_of("room", 0)
for yaw in range(0, 360, 45):                                          # the room is closed: every feedback pixel hits a surface
    for pitch in (-20, 30):
        sq = [s[:4] + (0,) + s[5:] for s in squares]
        cam = p46.camera((0.3, 1.7, 3.1), yaw, pitch)
        far = p46.square(cam[0] + cam[3] * 50, cam[1], -cam[2], 200, 1)
        assert p46.wanted(sq + [far], cam)[1] == 1, (yaw, pitch)
need = lambda *v: dict(zip(p46.SCENES, v))  # noqa: E731
assert p46.word_of(need(2656, 2656, 2656)) == "HOLDS" and p46.word_of(need(2657, 1, 1)) == "FAILS"
assert p46.word_of(need(1, 2657, 2657)) == "FAILS" and p46.word_of(need(1, 1, 2657)) == "PARTLY"
print("test_p46: ok")
