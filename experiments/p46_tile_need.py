"""P46: how many cache tiles does a view want when 32 materials are in the scene? Geometry only: no texture, no GPU, no training.

Why: P45 says that v3c with a cache stored as ASTC needs less GPU memory than ASTC from 31 materials on, with 2,512 tiles. That
size is the need of ONE view of EIGHT walls (2,336 tiles, measured in Unity). A review by Codex gpt-6.3-astra asked for the need of
32 materials before any other test. Henry approved it on 28 Dec 2026.

HOW. Unity draws a feedback picture at 1/8 of the screen, and each pixel names the two tiles that a trilinear lookup wants
(CacheFeedback.shader). This program does the same with rays against flat squares: the same pixels, the same mip level formula, the
same extra pairs close to a whole level, levels 5 and up not counted. "Wanted" = the different tiles in one feedback picture.

THE CHECK, before any view of 32 materials: the program must give the 12 counts that Unity measured (record u0041: floor, walls and
walk with 1, 2, 4 and 8 materials), walls exactly, floor and walk within 2%. If it does not, there is no result.
(A first version read the rows of the picture from the top and had 459 for 447 on the floor. No view of 32 materials was counted then.)

THE RULE, written on 28 Dec 2026 before the first view of 32 materials was counted. 1920x1080, 60 degrees, 1,000 views for each scene
(seed 0). All surfaces are 2 m squares with one whole texture, unless it says otherwise.
  walls   8 across and 4 high, 32 materials (the wall scene of Unity, four times as large). The camera faces them. Distance 1.2 m
          (the walk of Unity) to 6.93 m (the four rows fill the height), uniform in its logarithm. Walls fill every picture.
  room    4 m x 4 m x 8 m, closed. Floor, ceiling and the two long walls: 32 squares, 32 materials. The two ends show the first
          eight again. The camera is anywhere at least 0.5 m from a surface, any direction, 30 degrees down to 20 degrees up.
  boxes   31 cubes of 1 m, each with its own material on all six sides, at random places and angles on a floor of 16 m x 16 m that
          repeats one more material. The camera is 1.6 m high, not inside a cube, and looks at a random cube.
  Limit: 2,656 tiles. That is the largest cache at 32 materials that fits in one texture and still needs less memory than ASTC (P45).
  Need of a scene = the 95th percentile of the wanted tiles over its views. In the other views a few tiles are one level coarser.
    HOLDS   the need is at most 2,656 in all three scenes. Then the test on the 30 new materials is the next step.
    FAILS   the need is above it in walls, or in two scenes. Then this version of the idea ends.
    PARTLY  all else. Then Henry decides, and the claim names the kind of scene.
  Reported next to it, and they cannot change the word: median, 99th percentile and maximum; the break-even with a cache of the size
  of the need; the materials in view; and 2560x1440 and 3840x2160 with 200 views each.

SEEN BEFORE THE RULE: arithmetic by hand. 32 walls that fill the picture as the eight do want 2,336 again. The most that a surface
that faces the camera can want is about 2,650 at 1080p, and up to about 2,780 close to a whole mip level.

WHAT I EXPECT (guesses, written before the run): HOLDS, eight chances in ten. Need: walls about 2,480, room 1,800 to 2,300, boxes
1,000 to 2,000. The 99th percentile of walls is above the limit. At 2560x1440 all of them are about 1.8 times larger, so walls does not hold there.

THE LIMITS: one screen size for the word, still views with no motion, three made-up scenes and no game scene. It says nothing about
new tiles in a frame, which make new materials pop in, and nothing about ASTC with streaming.

Added on 28 Dec 2026 after the run (one run, 83 seconds). The text above and the code did not change after the first count:
results/logs/p46_rule_hash.log has the hash of 18:19, that is this file without this note.
  The word: FAILS. All 12 counts of Unity came out exactly. The need of walls is 2,743 tiles, 3% above the limit of 2,656. Room wants
  1,450 and boxes 673, so they hold, with a break-even of 19 and 10 materials.
  Guesses. Wrong: the word, the need of walls (2,480), room (1,800 to 2,300) and boxes (1,000 to 2,000). Right: the 99th percentile
  of walls is above the limit, and walls does not hold at 2560x1440.
  Why walls fails: all 62 views above the limit are within 0.04 of a whole mip level, where the shader asks for a third level.
  Without these extra pairs the need is 2,424. That is a different cache from the one in Unity, so it does not change the word.
  Separate code with no rays gives the same count in 992 of 1,000 views of walls (largest gap 1 tile). Ten other sets of 1,000 views
  need 2,660 to 2,741.
  Not tested, by arithmetic only: ASTC can use the same kind of cache, with its files on the disk. A 64x64 tile of the ASTC rivals
  takes about 2,800 bytes at the mean, a tile of the v3c cache 13,872. Against that rival v3c has no memory advantage.

Usage, from the repo root: p46_tile_need.py check | run
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [".", os.path.join(os.path.dirname(HERE), "scripts"), HERE]

SIZE, TILE, ALWAYS, LEVELS, SCALE = 2048, 64, 5, 12, 8
LIMIT, VIEWS, NEED = 2656, 1000, 95
SCENES = ("walls", "room", "boxes")
WORKERS = int(os.environ.get("WORKERS", "8"))


# ---- squares and rays --------------------------------------------------------------------------------------------------
def square(center, u, v, half, material, repeats=1.0):
    """A flat square. u, v: unit vectors along the texture; the texture repeats `repeats` times across it."""
    return np.array(center, float), np.array(u, float), np.array(v, float), half, material, repeats


def camera(position, yaw=0.0, pitch=0.0):
    """Unity's axes: x right, y up, z forward. pitch: degrees down."""
    y, p = math.radians(yaw), math.radians(pitch)
    forward = np.array([math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)])
    right = np.array([math.cos(y), 0.0, -math.sin(y)])
    return np.array(position, float), right, np.cross(forward, right), forward


def wanted(squares, cam, screen=(1920, 1080), jitter=0, parity=0, fov=60.0):
    """The set of (material, level, tile y, tile x) that one feedback picture names, and the materials in view."""
    origin, right, up, forward = cam
    w, h = screen[0] // SCALE, screen[1] // SCALE
    sx, sy = (jitter & 7) + 0.5 - SCALE / 2, (jitter >> 3) + 0.5 - SCALE / 2
    tall = math.tan(math.radians(fov / 2))
    px = ((np.arange(w + w % 2) + 0.5) * SCALE + sx) / screen[0] * 2 - 1               # whole 2x2 blocks, as a GPU draws them
    py = ((np.arange(h + h % 2) + 0.5) * SCALE + sy) / screen[1] * 2 - 1               # from the bottom: Unity draws this picture upside down on Metal
    d = forward + (px * tall * screen[0] / screen[1])[None, :, None] * right + (py * tall)[:, None, None] * up
    near = np.full(d.shape[:2], np.inf)
    texel, lod, mat = np.zeros(d.shape[:2] + (2,)), np.zeros(d.shape[:2]), np.full(d.shape[:2], -1)
    for center, u, v, half, material, repeats in squares:
        n = np.cross(u, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((center - origin) @ n) / (d @ n)
            hit = origin + d * t[..., None] - center
            a, b = hit @ u / half, hit @ v / half
        inside = (t > 0.01) & (np.abs(a) <= 1) & (np.abs(b) <= 1) & (t < near)
        if not inside.any():
            continue
        p = np.stack([a + 1, b + 1], -1) / 2 * repeats * SIZE
        dx = np.repeat(p[:, 1::2] - p[:, 0::2], 2, axis=1)
        dy = np.repeat(p[1::2] - p[0::2], 2, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            level = 0.5 * np.log2(np.maximum((dx ** 2).sum(-1), (dy ** 2).sum(-1))) - math.log2(SCALE)
        near[inside], texel[inside], lod[inside], mat[inside] = t[inside], p[inside], level[inside], material
    keep = np.zeros_like(mat, bool)
    keep[:h, :w] = mat[:h, :w] >= 0
    yy, xx = np.nonzero(keep)
    p, m, lod = texel[keep], mat[keep], np.clip(lod[keep], 0, LEVELS - 1)
    lower = np.floor(lod).astype(int)
    between = lod - lower
    first, second = lower.copy(), np.where(between > 0, lower + 1, lower)
    other = ((xx + yy + parity) & 1) == 1
    low, high = other & (between < 0.04) & (lower > 0), other & (between > 0.96)
    first[low], second[low] = lower[low] - 1, lower[low]
    first[high], second[high] = lower[high] + 1, lower[high] + 2
    codes = []
    for level in (first, second):
        k = level < ALWAYS
        side = SIZE >> level[k]
        at = (p[k] / (1 << level[k])[:, None]) % side[:, None]
        tile = np.minimum((at // TILE).astype(int), (side // TILE - 1)[:, None])
        codes.append(((m[k] * 8 + level[k]) * 32 + tile[:, 1]) * 32 + tile[:, 0])
    return np.unique(np.concatenate(codes)), len(np.unique(m))


# ---- Unity's three arrangements (ManyDemo.cs) --------------------------------------------------------------------------
X, Y, Z = np.eye(3)


def unity_scene(name, count):
    if name == "floor":
        return [square((-1 + 2 * (p % 2), 0, 1 + 2 * (p // 2)), X, -Z, 1, p % count) for p in range(8)], lambda f: camera((0, 1, -0.5), 0, 30)
    if name == "walls":
        return [square((-3 + 2 * (p % 4), 1 - 2 * (p // 4), 0), X, -Y, 1, p % count) for p in range(8)], lambda f: camera((0, 0, -3.46))
    return [square((1 + 2 * p, 0, 0), X, -Y, 1, p % count) for p in range(8)], lambda f: camera((16 * f / 599, 0, -1.2))


def unity_count(job):
    """most_tiles_wanted_in_one_frame: 200 frames of a still view (the shift repeats after 64), 600 frames of the walk."""
    name, count = job
    squares, at = unity_scene(name, count)
    return max(len(wanted(squares, at(f), jitter=(f * 37) % 64, parity=f & 1)[0]) for f in range(600 if name == "walk" else 64))


def check(pool):
    record = next(r for r in map(json.loads, open("results/unity_runs.jsonl")) if r.get("run_id") == "u0041")
    want = {(r["arrangement"], r["materials"]): r["most_tiles_wanted_in_one_frame"] for r in record["rows"]}
    jobs = [(a, n) for a in ("walls", "floor", "walk") for n in (1, 2, 4, 8)]
    for job, got in zip(jobs, pool.map(unity_count, jobs, 1)):
        print("%-6s %d materials: %5d tiles, Unity %5d" % (job + (got, want[job])), flush=True)
        assert got == want[job] if job[0] == "walls" else abs(got / want[job] - 1) <= 0.02, job
    print("THE CHECK PASSED", flush=True)


# ---- the three scenes with 32 materials --------------------------------------------------------------------------------
def view_of(scene, seed):
    """(squares, camera) of one view."""
    rng = np.random.default_rng([SCENES.index(scene), seed])
    if scene == "walls":
        squares = [square((-7 + 2 * (p % 8), 3 - 2 * (p // 8), 0), X, -Y, 1, p) for p in range(32)]
        z = math.exp(rng.uniform(math.log(1.2), math.log(6.93)))
        y = max(0.0, 4 - z * math.tan(math.radians(30)))
        x = max(0.0, 8 - z * math.tan(math.radians(30)) * 16 / 9)
        return squares, camera((rng.uniform(-x, x), rng.uniform(-y, y), -z))
    if scene == "room":
        squares = [square((sx, 0, 1 + 2 * k), X, -Z, 1, 2 * k + (sx > 0)) for k in range(4) for sx in (-1, 1)]
        squares += [square((sx, 4, 1 + 2 * k), X, Z, 1, 8 + 2 * k + (sx > 0)) for k in range(4) for sx in (-1, 1)]
        squares += [square((-2, 1 + 2 * r, 1 + 2 * k), Z, -Y, 1, 16 + 2 * k + r) for k in range(4) for r in range(2)]
        squares += [square((2, 1 + 2 * r, 1 + 2 * k), -Z, -Y, 1, 24 + 2 * k + r) for k in range(4) for r in range(2)]
        squares += [square((sx, 1 + 2 * r, z), X, -Y, 1, 4 * (z > 0) + 2 * r + (sx > 0)) for z in (0, 8) for r in range(2) for sx in (-1, 1)]
        return squares, camera((rng.uniform(-1.5, 1.5), rng.uniform(0.5, 3.5), rng.uniform(0.5, 7.5)), rng.uniform(0, 360), rng.uniform(-20, 30))
    places = rng.uniform(-7, 7, (31, 2))
    turns = rng.uniform(0, 2 * math.pi, 31)
    squares = [square((0, 0, 0), X, -Z, 8, 31, repeats=8)]
    for m, ((x, z), turn) in enumerate(zip(places, turns)):
        a, b = np.array([math.cos(turn), 0, math.sin(turn)]), np.array([-math.sin(turn), 0, math.cos(turn)])
        c = np.array([x, 0.5, z])
        squares += [square(c + s * a / 2, b, -Y, 0.5, m) for s in (-1, 1)] + [square(c + s * b / 2, a, -Y, 0.5, m) for s in (-1, 1)]
        squares += [square(c + s * Y / 2, a, b, 0.5, m) for s in (-1, 1)]
    while True:
        at = rng.uniform(-7, 7, 2)
        if np.hypot(*(places - at).T).min() > 0.9:
            break
    look = places[rng.integers(31)] - at
    down = math.degrees(math.atan2(1.6 - 0.5, np.hypot(*look)))
    return squares, camera((at[0], 1.6, at[1]), math.degrees(math.atan2(look[0], look[1])), down)


def count_view(job):
    scene, seed, screen = job
    squares, cam = view_of(scene, seed)
    tiles, seen = wanted(squares, cam, screen, jitter=(seed * 37) % 64, parity=seed & 1)
    return len(tiles), seen


def word_of(need):
    over = [s for s in SCENES if need[s] > LIMIT]
    return "HOLDS" if not over else "FAILS" if "walls" in over or len(over) >= 2 else "PARTLY"


def run(pool):
    from p45_cache_flip import corrected, most_tiles
    rival = json.load(open("results/cache_flip.json"))["summary"]["the encoder in Unity, FLIP (the rule)"]["mean"]
    assert min(most_tiles(32, rival)) == LIMIT
    rows = {}
    for screen, views in (((1920, 1080), VIEWS), ((2560, 1440), 200), ((3840, 2160), 200)):
        for scene in SCENES:
            got = np.array(pool.map(count_view, [(scene, k, screen) for k in range(views)], 8))
            tiles = got[:, 0]
            need = int(math.ceil(np.percentile(tiles, NEED)))
            rows["%dx%d %s" % (screen + (scene,))] = {
                "views": views, "median": float(np.median(tiles)), "need": need, "p99": float(np.percentile(tiles, 99)), "most": int(tiles.max()),
                "held": float((tiles <= LIMIT).mean()), "materials_in_view": float(np.median(got[:, 1])), "break_even": corrected(rival, need), "tiles": tiles.tolist()}
    word = word_of({s: rows["1920x1080 " + s]["need"] for s in SCENES})
    out = ["# How many cache tiles a view wants with 32 materials in the scene (P46)", "",
           "Geometry only, still views, seed 0. The scenes, the rule and the check against Unity: `experiments/p46_tile_need.py`.", "",
           "**The word of the rule: %s.** The limit is %s tiles: at 32 materials, the largest cache in one texture that still needs less memory than ASTC (P45)." % (word, format(LIMIT, ",")), "",
           "| screen and scene | views | median | need (95th percentile) | 99th percentile | most | views that the limit holds | materials in view, median | break-even with a cache of the need |", "|" + "---|" * 9]
    for key, r in rows.items():
        out.append("| %s | %d | %.0f | %d | %.0f | %d | %.1f%% | %.0f | %s |" % (key, r["views"], r["median"], r["need"], r["p99"], r["most"], 100 * r["held"], r["materials_in_view"], r["break_even"]))
    text = "\n".join(out) + "\n"
    json.dump({"word": word, "limit": LIMIT, "rows": rows}, open("results/tile_need.json", "w"))
    open("results/figures/tile_need_table.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    import multiprocessing as mp
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("check", "run"):
        raise SystemExit(__doc__)
    with mp.Pool(WORKERS) as workers:
        check(workers)
        if what == "run":
            run(workers)
