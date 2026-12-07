"""A third set of materials that no method has compressed, for the clean test of the recipes that come after v3.

    python scripts/select_holdout3.py             query ambientcg.com, write textures/holdout3/selection.json (one time)
    python scripts/select_holdout3.py manifests   write textures/acg_<id>/material.json for every pick and reserve
    python scripts/select_holdout3.py fetch       download the picks (about 2 GB of zips); a pick whose pack fails the
                                                  check is replaced by the next reserve, with the reason written down

Why a third set: the second set (textures/holdout2/selection.json) is used by the clean test of v3 and v3s (P29).
The variants that come after it (P31) need materials that no run of codec A has touched.

The rule is the rule of scripts/select_holdout2.py, with another seed and a longer list of materials that are out:
  1. The list is every asset of type Material that the ambientcg.com list API returns on the day of the query.
  2. Eligible = its map list has color, normal, roughness and ambient occlusion, it has a 2K-PNG download, and it is
     not a material this repository has used or named: the seven ambientCG development materials, and every id in
     textures/bench30/selection.json and textures/holdout2/selection.json (picks, reserves, and the ids of their
     replacements).
  3. The eligible ids are sorted, then shuffled with random.Random(20261207). The first 30 are the picks, the next 10
     are reserves, in that order.
  4. A pick is replaced by the next reserve only if its download does not hold a square 2048x2048 PNG of each of the
     four maps. Every replacement is written into the selection file with the reason. Nothing is replaced because of
     a result.
No material is looked at before the draw. The selection file is committed before the first run on these materials,
and the script refuses to draw a second time.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import select_materials as sm  # noqa: E402
from fetch_assets import ROOT, fetch_one  # noqa: E402

OUT = os.path.join(ROOT, "textures", "holdout3", "selection.json")
EARLIER = [os.path.join(ROOT, "textures", name, "selection.json") for name in ("bench30", "holdout2")]
SEED = 20261207
PICKS, RESERVES = 30, 10


def used():
    """Every ambientCG id this repository has used or named in its earlier selections."""
    ids = set(sm.ALREADY)
    for path in EARLIER:
        earlier = json.load(open(path))
        ids |= set(earlier["picks"]) | set(earlier["reserves"])
        for r in earlier["replacements"]:
            ids |= {r["removed"], r["added"]}
    return ids


def select():
    if os.path.exists(OUT):
        raise SystemExit("%s is there: the draw is made one time only" % os.path.relpath(OUT, ROOT))
    out_of_the_draw = used()
    sm.OUT, sm.SEED, sm.PICKS, sm.RESERVES, sm.ALREADY = OUT, SEED, PICKS, RESERVES, out_of_the_draw
    sm.select()
    record = json.load(open(OUT))
    record["rule"] = "see the docstring of scripts/select_holdout3.py"
    record["ids_out_of_the_draw"] = len(out_of_the_draw)
    assert not (set(record["picks"]) | set(record["reserves"])) & out_of_the_draw
    with open(OUT, "w", newline="\n") as f:
        json.dump(record, f, indent=1)
        f.write("\n")


def manifests():
    record = json.load(open(OUT))
    for asset in record["picks"] + record["reserves"]:
        folder = os.path.join(ROOT, "textures", "acg_" + asset.lower())
        os.makedirs(folder, exist_ok=True)
        pre = asset + "_2K-PNG_"
        manifest = {
            "name": "%s (ambientCG, 2K, CC0). Material of the third held-out set, drawn by scripts/select_holdout3.py before any result." % asset,
            "source": "https://ambientcg.com/a/" + asset,
            "license": "CC0",
            "maps": {
                "color": {"file": pre + "Color.png", "channels": 3, "space": "srgb"},
                "normal": {"file": pre + "NormalGL.png", "channels": 3, "space": "linear", "renormalize": True,
                           "note": "OpenGL convention. Renormalized at load, because ASTC normal mode assumes unit length."},
                "roughness": {"file": pre + "Roughness.png", "channels": 1, "space": "linear"},
                "ao": {"file": pre + "AmbientOcclusion.png", "channels": 1, "space": "linear"},
            },
        }
        with open(os.path.join(folder, "material.json"), "w", newline="\n") as f:
            json.dump(manifest, f, indent=2)
    print("wrote %d manifests" % len(record["picks"] + record["reserves"]))


def fetch():
    """As fetch_bench30 of scripts/fetch_assets.py, for this selection file."""
    sel = json.load(open(OUT))
    picks, reserves, changed = list(sel["picks"]), list(sel["reserves"]), False
    i = 0
    while i < len(picks):
        asset = picks[i]
        print("%s: fetching" % asset, flush=True)
        reason = fetch_one(asset, os.path.join(ROOT, "textures", "acg_" + asset.lower()))
        if reason is None:
            i += 1
            continue
        if not reserves:
            raise SystemExit("%s cannot be used (%s) and no reserve is left" % (asset, reason))
        new = reserves.pop(0)
        print("%s: replaced by %s, because %s" % (asset, new, reason))
        sel["replacements"].append({"removed": asset, "added": new, "reason": reason})
        picks[i] = new
        changed = True
    if changed:
        sel["picks"], sel["reserves"] = picks, reserves
        with open(OUT, "w", newline="\n") as f:
            json.dump(sel, f, indent=1)
            f.write("\n")
    print("holdout3: %d materials ready, %d replaced" % (len(picks), len(sel["replacements"])))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "select"
    {"select": select, "manifests": manifests, "fetch": fetch}[what]()
