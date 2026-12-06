"""P26: the surface materials of the Unreal scene "Hutong After Rain" as 2048x2048 PNG files, for a test outside ambientCG.

Usage: scripts/hutong_extract.py [UNREAL_PROJECT]      default: ~/HutongAfterRain
       scripts/hutong_extract.py check [UNREAL_PROJECT]  the brick wall made this way against textures/hutong_wall

No Unreal editor is needed and nothing is written into the Unreal project. A texture asset (.uasset) of that scene holds
its source picture as one JPEG stream (8192x8192). This script finds the JPEG in the file, decodes it, and scales it
to 2048 with Lanczos, as the wall of textures/hutong_wall was made from its Unreal export.
  T_<name>_D    colour (sRGB)
  T_<name>_N    normal, as stored
  T_<name>_ARM  R = AO, G = roughness (B = metal, not used)
  T_<name>_R    roughness alone; such a surface has no AO map, and AO is then constant white (what an engine uses)
Output: textures/hts_<name>/ with material.json. These surfaces are mostly assets from online libraries, so the
folders are not in git (.gitignore: textures/hts_*/), and no picture of them goes into the repository. Only numbers do.
"""
import io
import json
import os
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SURFACES = ["BrickPavement02", "CrackedConcrete", "GreyRoofTiles", "LargeGreyTiles", "RockTileFloor", "WoodPeelingPaint"]
SIZE = 2048


def picture(path):
    """The JPEG stream inside a texture asset, decoded."""
    data = open(path, "rb").read()
    start = data.find(b"\xff\xd8\xff")
    if start < 0:
        sys.exit("no JPEG stream in " + path)
    im = Image.open(io.BytesIO(data[start:]))
    im.load()
    return im


def small(im):
    return im.resize((SIZE, SIZE), Image.LANCZOS)


def surface(project, name, out):
    folder = os.path.join(project, "Content", "Hutong", "Imported", "Surfaces", name)
    asset = lambda kind: os.path.join(folder, "T_%s_%s.uasset" % (name, kind))  # noqa: E731
    os.makedirs(out, exist_ok=True)
    key = name.lower()
    small(picture(asset("D")).convert("RGB")).save(os.path.join(out, key + "_color_2k.png"))
    small(picture(asset("N")).convert("RGB")).save(os.path.join(out, key + "_normal_2k.png"))
    if os.path.exists(asset("ARM")):
        arm = picture(asset("ARM")).convert("RGB")
        small(arm.getchannel("R")).save(os.path.join(out, key + "_ao_2k.png"))
        small(arm.getchannel("G")).save(os.path.join(out, key + "_roughness_2k.png"))
        ao_note = "R channel of T_%s_ARM" % name
        rough_note = "G channel of T_%s_ARM" % name
    else:
        small(picture(asset("R")).convert("L")).save(os.path.join(out, key + "_roughness_2k.png"))
        Image.fromarray(np.full((SIZE, SIZE), 255, np.uint8)).save(os.path.join(out, key + "_ao_2k.png"))
        ao_note = "the surface has no AO map: constant white"
        rough_note = "T_%s_R" % name
    manifest = {"name": "hts_%s (%s from Hutong After Rain, 8K JPEG source scaled to 2K with Lanczos)" % (key, name),
                "source": "Hutong After Rain, Content/Hutong/Imported/Surfaces/%s (an asset of the scene, mostly from online libraries; "
                          "not in this repository)" % name,
                "maps": {"color": {"file": key + "_color_2k.png", "channels": 3, "space": "srgb"},
                         "normal": {"file": key + "_normal_2k.png", "channels": 3, "space": "linear", "renormalize": True,
                                    "note": "as stored in the asset; scaled, then made unit length again"},
                         "roughness": {"file": key + "_roughness_2k.png", "channels": 1, "space": "linear", "note": rough_note},
                         "ao": {"file": key + "_ao_2k.png", "channels": 1, "space": "linear", "note": ao_note}}}
    json.dump(manifest, open(os.path.join(out, "material.json"), "w"), indent=2)
    return manifest


if __name__ == "__main__":
    args = sys.argv[1:]
    check = args[:1] == ["check"]
    project = os.path.expanduser((args[1:] if check else args)[0] if (args[1:] if check else args) else "~/HutongAfterRain")
    if check:
        out = "out/hts_check_brickwall08"
        surface(project, "BrickWall08", out)
        for mine, theirs in (("color", "color"), ("normal", "normal_dx"), ("roughness", "roughness"), ("ao", "ao")):
            a = np.asarray(Image.open(os.path.join(out, "brickwall08_%s_2k.png" % mine)).convert("RGB"), np.int16)
            b = np.asarray(Image.open("textures/hutong_wall/hutong_wall_%s_2k.png" % theirs).convert("RGB"), np.int16)
            d = np.abs(a - b)
            print("%-9s largest difference %d, mean %.3f, equal %.1f%%, PSNR %.1f dB" % (
                mine, d.max(), d.mean(), 100 * (d == 0).mean(), 10 * np.log10(255.0 ** 2 / max((d.astype(np.float64) ** 2).mean(), 1e-12))))
        sys.exit(0)
    for name in SURFACES:
        m = surface(project, name, "textures/hts_" + name.lower())
        print("textures/hts_%-18s AO: %s" % (name.lower(), m["maps"]["ao"]["note"]))
