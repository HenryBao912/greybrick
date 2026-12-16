"""P40: which map makes the lit picture of a v3c file wrong? A diagnosis, with no training and no rule.

Why: in P39 (the file against Basis by FLIP of a lit picture) v3c lost on the two smooth materials, Tiles101 and
WoodFloor051, and the loss is in case 5, the mirror highlight. RTXNTC is also better there. Before a training idea is
tried, this finds the map that causes the error. It was made after the result of P39 was seen. It does not change the
word of P39, and it is not evidence for or against codec A: it only says where to look.

The picture, the exposure and the FLIP call are those of experiments/p39_flip.py, not changed. Level 0, the eight
development materials, the v3c files of P39 and the rival that P39 found for each. For the v3c decode and for the rival:
  as it is       must give the score of P39 again (within 1e-9), or the script stops
  fix <map>      the same maps, but <map> is taken from the uncompressed material: how much of the error goes away
  fix N+R        normal and roughness both uncompressed
  only <map>     the uncompressed material with only <map> from the codec: the error of that map alone
  Z rebuilt      v3c only: Z made from its X and Y, as the Basis textures do it (a change of the decoder, not of the file)
FLIP errors do not add, so the parts are not shares of a whole. `fix` and `only` are both given for that reason.
Also for each map: the mean absolute error, the mean signed error (a bias) in steps of 255, the normal angle in
degrees, and the roughness of the material (percentiles, and the share at or below the clamp of P39).

WHAT I EXPECT (guesses, written before the run). In case 5 on Tiles101 and WoodFloor051 the normal is the largest single
cause (`fix normal` lowers the error most), roughness is second, color and AO do almost nothing. On the six others in
case 5: roughness and normal share it. `Z rebuilt` changes a score by less than 2%.

Added on 16 Dec 2026 after the run (the guesses and this script were not in git before the run):
  Right: in case 5 the normal is the largest single cause on both smooth materials, roughness is second on
  WoodFloor051 (almost nothing on Tiles101), color and AO do almost nothing there, and `Z rebuilt` changes a score by
  under 2%. Wrong: on the six others it is color and normal that share the error; `fix roughness` lowers case 5 by 11%
  at the most.
  Not expected: on Tiles101 v3c has half the normal error of its rival (0.73 against 1.57 degrees) and a worse
  highlight. `spread` was written after that to look for the reason: on the flat texels, which catch the highlight,
  v3c has X and Y exact on 52% and the Basis mix on 80%.
  A fault in the picture of P39, found here: Tiles101 has a roughness at or below the clamp of 0.045 on 27.6% of its
  texels. There a turn of the normal by one 8-bit step leaves 0.4% of the highlight of a point light (49.5% at
  roughness 0.11, 99.1% at 0.34). So the figure of Tiles101 is mostly a test of the last 8-bit step of the normal.
  WoodFloor051 does not have this problem (roughness 0.32 to 0.41). The word of P39 stays as it is.

Usage, from the repo root (Mac, CPU; the Basis decodes of P39 must be in runs_cache/p39_basis):
  p40_which_map.py run [MATERIAL ...]   writes results/flip/which_map/<material>.json
  p40_which_map.py table                writes results/figures/which_map_table.md
  p40_which_map.py spread               the normal errors on flat and on not flat texels, four materials (printed only)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ".")
sys.path.insert(0, HERE)
import p39_flip as p39  # noqa: E402

OUT, TABLE = "results/flip/which_map", "results/figures/which_map_table.md"
MAPS = {"color": [0, 1, 2], "normal": [3, 4, 5], "roughness": [6], "AO": [7]}
SMOOTH = ("acg_tiles101", "acg_woodfloor051")


def mixed(base, source, channels):
    out = base.copy()
    out[..., channels] = source[..., channels]
    return out


def facts(ref, maps):
    """Errors of each map in steps of 255, and the normal angle."""
    from ntc import metrics
    d = maps.astype(np.int16) - ref.astype(np.int16)
    out = {m: {"mean_abs": float(np.abs(d[..., c]).mean()), "mean_signed": float(d[..., c].mean())} for m, c in MAPS.items()}
    out["normal"]["angle_deg"] = float(metrics.normal_angle_deg(ref[..., 3:6], maps[..., 3:6]))
    return out


def run(names):
    from p18_astc_layouts import rebuild_z
    todo = p39.materials()
    os.makedirs(OUT, exist_ok=True)
    for material in names or list(todo):
        folder, rec, _ = todo[material]
        ref = p39.reference(material)[0]
        scene, old = p39.Scene(ref), p39.result(material)
        ours, _ = p39.decode_v3c(folder, rec, ref)
        rough = ref[..., 6] / 255.0
        out = {"material": material, "scale": scene.scale,
               "roughness_percentiles_5_50_95": [float(x) for x in np.percentile(rough, (5, 50, 95))],
               "share_at_clamp": float((rough <= p39.MIN_ROUGH).mean())}
        want = {"v3c": p39.whole_lines(p39.out_path(material))[0]["errors"], "rival": old["first"]["errors"]}
        for key, maps in (("v3c", ours), ("rival", p39.Mixes(material).maps(old["first"]["mix"]))):
            sets = {"as it is": maps}
            for m, c in MAPS.items():
                sets["fix " + m] = mixed(maps, ref, c)
            sets["fix N+R"] = mixed(maps, ref, MAPS["normal"] + MAPS["roughness"])
            for m, c in MAPS.items():
                sets["only " + m] = mixed(ref, maps, c)
            if key == "v3c":
                z = maps.copy()
                z[..., 5] = rebuild_z(z[..., 3], z[..., 4])
                sets["Z rebuilt"] = z
            out[key] = {"facts": facts(ref, maps), "errors": {name: scene.errors(x) for name, x in sets.items()}}
            gap = max(abs(a - b) for a, b in zip(out[key]["errors"]["as it is"], want[key]))
            assert gap <= 1e-9, "%s %s: not the score of P39 (gap %g)" % (material, key, gap)
        json.dump(out, open(os.path.join(OUT, material + ".json"), "w"), indent=1)
        print(material, "done", flush=True)


def table():
    rows = {m: json.load(open(os.path.join(OUT, m + ".json"))) for m in p39.materials()}
    names = ["as it is"] + ["fix " + m for m in MAPS] + ["fix N+R"] + ["only " + m for m in MAPS] + ["Z rebuilt"]
    out = ["# Which map makes the lit picture wrong? (P40, a diagnosis after P39)", "",
           "FLIP, the picture of `experiments/p39_flip.py`. `fix X` = map X from the uncompressed material; `only X` = all maps uncompressed but X.",
           "The method and the guesses: `experiments/p40_which_map.py`. Records: `results/flip/which_map/`.", ""]
    for title, pick in (("Case 5, the mirror highlight", lambda e: e[4]), ("Cases 1 to 4, the mean", lambda e: sum(e[:4]) / 4), ("The score, the mean of the five cases", lambda e: sum(e) / 5)):
        out += ["## " + title, "", "| material | | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 2)]
        for m, r in rows.items():
            for key in ("v3c", "rival"):
                out.append("| %s | %s | %s |" % (p39.name(m), key, " | ".join("%.5f" % pick(r[key]["errors"][n]) if n in r[key]["errors"] else "-" for n in names)))
        out.append("")
    out += ["## The maps: mean absolute error and mean signed error, in steps of 255", "",
            "| material | | roughness of the material, 5%, 50%, 95% | share at the clamp | exposure scale | color | normal | angle | roughness | AO |", "|" + "---|" * 10]
    for m, r in rows.items():
        for key in ("v3c", "rival"):
            f = r[key]["facts"]
            cell = lambda n: "%.2f (%+.2f)" % (f[n]["mean_abs"], f[n]["mean_signed"])  # noqa: E731
            out.append("| %s | %s | %s | %.1f%% | %.3f | %s | %s | %.2f deg | %s | %s |" % (
                p39.name(m), key, " ".join("%.2f" % x for x in r["roughness_percentiles_5_50_95"]), 100 * r["share_at_clamp"], r["scale"],
                cell("color"), cell("normal"), f["normal"]["angle_deg"], cell("roughness"), cell("AO")))
    open(TABLE, "w", newline="\n").write("\n".join(out) + "\n")
    print("\n".join(out))


def spread():
    import math
    def unit(maps):
        v = maps[..., 3:6].astype(np.float32) / 255 * 2 - 1
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    print("the part of the highlight (GGX D) that is left when the normal turns by one 8-bit step, 0.45 degrees:")
    for r in (0.045, 0.11, 0.24, 0.34, 0.56, 0.70, 0.88):
        a2, s2 = r ** 4, math.sin(math.radians(0.45)) ** 2
        print("  roughness %.3f: %.1f%%" % (r, 100 * (a2 / (a2 + (1 - a2) * s2)) ** 2))
    todo = p39.materials()
    for m in SMOOTH + ("standin_bricks", "acg_rock035"):
        folder, rec, _ = todo[m]
        ref = p39.reference(m)[0]
        n = unit(ref)
        flat = np.degrees(np.arccos(np.clip(n[..., 2], -1, 1))) < 0.75
        print("%s: flat texels (tilt under 0.75 degrees) %.1f%%" % (m, 100 * flat.mean()))
        for key, maps in (("v3c", p39.decode_v3c(folder, rec, ref)[0]), ("rival", p39.Mixes(m).maps(p39.result(m)["first"]["mix"]))):
            angle = np.degrees(np.arccos(np.clip((n * unit(maps)).sum(-1), -1, 1)))
            exact = (maps[..., 3:5] == ref[..., 3:5]).all(-1)
            for part, mask in (("flat", flat), ("not flat", ~flat)):
                print("   %-5s %-8s mean %.2f deg, median %.2f, 99%% %.1f, X and Y exact on %.1f%%" % (
                    key, part, angle[mask].mean(), np.median(angle[mask]), np.percentile(angle[mask], 99), 100 * exact[mask].mean()))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        run(sys.argv[2:])
    elif what == "table":
        table()
    elif what == "spread":
        spread()
    else:
        raise SystemExit(__doc__)
