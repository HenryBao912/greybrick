"""Pick the materials of the larger benchmark by a rule that is fixed before any of them is compressed.

    python scripts/select_materials.py            query ambientcg.com, write textures/bench30/selection.json
    python scripts/select_materials.py manifests  write textures/acg_<id>/material.json for every pick

The rule:
  1. The list is every asset of type Material that the ambientcg.com list API returns on the day of the query.
  2. Eligible = its map list has color, normal, roughness and ambient occlusion (the eight channels the codec stores),
     it has a 2K-PNG download, and it is not one of the seven ambientCG materials already measured
     (Bricks059, Bark012, Fabric061, Ground054, Rock035, Tiles101, WoodFloor051).
  3. The eligible asset ids are sorted, then shuffled with random.Random(SEED). The first 30 are the picks,
     the next 15 are reserves, in that order.
  4. A pick is replaced by the next reserve only if its download does not hold a square 2048x2048 PNG of each of
     the four maps (Color, NormalGL, Roughness, AmbientOcclusion). Every replacement is written down by
     scripts/fetch_assets.py bench30, with the reason. Nothing is replaced because of a result.

No material is looked at before the draw, and no result exists when the selection file is written. The file is
committed before the first run on these materials.
"""
import json
import os
import random
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "textures", "bench30", "selection.json")
SEED = 20261202
PICKS, RESERVES = 30, 15
NEEDED = {"color", "normal", "roughness", "ambientocclusion"}
ALREADY = {"Bricks059", "Bark012", "Fabric061", "Ground054", "Rock035", "Tiles101", "WoodFloor051"}
API = "https://ambientcg.com/api/v2/full_json?type=Material&sort=Alphabet&limit=100&offset=%d&include=downloadData,mapData"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "select_materials.py"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def has_2k_png(asset):
    for folder in (asset.get("downloadFolders") or {}).values():
        for kind in (folder.get("downloadFiletypeCategories") or {}).values():
            for d in kind.get("downloads") or []:
                if d.get("attribute") == "2K-PNG":
                    return True
    return False


def select():
    assets, offset, total = [], 0, None
    while total is None or offset < total:
        page = get(API % offset)
        total = page["numberOfResults"]
        assets += page["foundAssets"]
        offset += 100
    ids = sorted({a["assetId"] for a in assets})
    by_id = {a["assetId"]: a for a in assets}
    eligible = []
    for i in ids:
        a = by_id[i]
        maps = {m.lower().replace("_", "").replace(" ", "").replace("-", "") for m in (a.get("maps") or [])}   # the API says "ambient-occlusion"
        if NEEDED <= maps and has_2k_png(a) and i not in ALREADY:
            eligible.append(i)
    order = list(eligible)
    random.Random(SEED).shuffle(order)
    record = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "see the docstring of scripts/select_materials.py",
        "source": "ambientcg.com list API, type Material",
        "assets_listed": len(ids), "eligible": len(eligible), "seed": SEED,
        "picks": order[:PICKS], "reserves": order[PICKS:PICKS + RESERVES],
        "categories_of_picks": {i: by_id[i].get("displayCategory") for i in order[:PICKS]},
        "replacements": [],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(record, f, indent=1)
    print("%d materials listed, %d eligible, %d picked, %d reserves -> %s" % (
        len(ids), len(eligible), len(record["picks"]), len(record["reserves"]), os.path.relpath(OUT, ROOT)))
    for i in record["picks"]:
        print("  %-28s %s" % (i, record["categories_of_picks"][i]))


def manifests():
    """The same form as textures/acg_bark012/material.json, for every pick and reserve."""
    record = json.load(open(OUT))
    for asset in record["picks"] + record["reserves"]:
        folder = os.path.join(ROOT, "textures", "acg_" + asset.lower())
        os.makedirs(folder, exist_ok=True)
        pre = asset + "_2K-PNG_"
        manifest = {
            "name": "%s (ambientCG, 2K, CC0). Benchmark material, drawn by scripts/select_materials.py before any result." % asset,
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
        with open(os.path.join(folder, "material.json"), "w") as f:
            json.dump(manifest, f, indent=2)
    print("wrote %d manifests" % len(record["picks"] + record["reserves"]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "manifests":
        manifests()
    else:
        select()
