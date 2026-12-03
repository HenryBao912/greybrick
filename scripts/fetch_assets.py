"""Download what the repo does not carry: the astcenc binary and the six extra ambientCG materials.

    python scripts/fetch_assets.py              everything
    python scripts/fetch_assets.py astcenc      the ASTC encoder only (2 MB)
    python scripts/fetch_assets.py materials    the six materials only (about 420 MB of zips, 4 PNGs kept from each)
    python scripts/fetch_assets.py bench30      the 30 benchmark materials of textures/bench30/selection.json (about 2 GB of zips)

astcenc 5.7.1 goes to tools/astcenc/bin/astcenc, where ntc/astc.py looks for it. The zip is checked against the
SHA-256 from the release page. Only the macOS build is fetched here, because that is the one every number in the
repo was measured with. On another system, put an astcenc 5.7.1 binary at that path yourself.

The materials are CC0 files from ambientcg.com (2K PNG packs). Each textures/acg_*/material.json names its page.
The hutong wall and the stand-in bricks are already in the repo.
"""
import hashlib
import io
import json
import os
import platform
import stat
import struct
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASTCENC_URL = "https://github.com/ARM-software/astc-encoder/releases/download/5.7.1/astcenc-5.7.1-macos-universal.zip"
ASTCENC_SHA256 = "cb2dd75e33fcc12ebaae9e2230649e30da10c152b029a6d2f3440f6d45ed5c45"

# folder in textures/ -> asset name on ambientcg.com
MATERIALS = {
    "acg_bark012": "Bark012",
    "acg_fabric061": "Fabric061",
    "acg_ground054": "Ground054",
    "acg_rock035": "Rock035",
    "acg_tiles101": "Tiles101",
    "acg_woodfloor051": "WoodFloor051",
}
MAPS = ["Color", "NormalGL", "Roughness", "AmbientOcclusion"]


def download(url):
    req = urllib.request.Request(url, headers={"User-Agent": "fetch_assets.py"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def fetch_astcenc():
    target = os.path.join(ROOT, "tools", "astcenc", "bin", "astcenc")
    if os.path.exists(target):
        print("astcenc: already at", os.path.relpath(target, ROOT))
        return
    if platform.system() != "Darwin":
        print("astcenc: this script fetches the macOS build only. Put an astcenc 5.7.1 binary at tools/astcenc/bin/astcenc.")
        return
    data = download(ASTCENC_URL)
    digest = hashlib.sha256(data).hexdigest()
    if digest != ASTCENC_SHA256:
        raise SystemExit("astcenc: SHA-256 of the download is %s, expected %s. Nothing was written." % (digest, ASTCENC_SHA256))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z, open(target, "wb") as f:
        f.write(z.read("bin/astcenc"))
    os.chmod(target, os.stat(target).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print("astcenc: wrote", os.path.relpath(target, ROOT))


def fetch_materials():
    for folder, asset in MATERIALS.items():
        names = ["%s_2K-PNG_%s.png" % (asset, m) for m in MAPS]
        dest = os.path.join(ROOT, "textures", folder)
        if all(os.path.exists(os.path.join(dest, n)) for n in names):
            print("%s: already there" % folder)
            continue
        print("%s: downloading %s_2K-PNG.zip" % (folder, asset), flush=True)
        data = download("https://ambientcg.com/get?file=%s_2K-PNG.zip" % asset)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in names:
                with open(os.path.join(dest, n), "wb") as f:
                    f.write(z.read(n))
        print("%s: wrote %d files" % (folder, len(names)))


def png_size(data):
    """Width and height from the IHDR chunk of a PNG file."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", data[16:24])


def fetch_one(asset, dest):
    """Download one 2K-PNG pack and keep the four maps. Returns None, or the reason the pack cannot be used."""
    names = ["%s_2K-PNG_%s.png" % (asset, m) for m in MAPS]
    if all(os.path.exists(os.path.join(dest, n)) for n in names):
        return None
    data = download("https://ambientcg.com/get?file=%s_2K-PNG.zip" % asset)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        inside = set(z.namelist())
        for n in names:
            if n not in inside:
                return "the pack has no file %s" % n
        files = {n: z.read(n) for n in names}
    for n, d in files.items():
        if png_size(d) != (2048, 2048):
            return "%s is %s, not 2048x2048" % (n, png_size(d))
    os.makedirs(dest, exist_ok=True)
    for n, d in files.items():
        with open(os.path.join(dest, n), "wb") as f:
            f.write(d)
    return None


def fetch_bench30():
    """The picks of scripts/select_materials.py. A pick whose pack does not hold four square 2048 maps is replaced
    by the next reserve, and the replacement is written into the selection file with the reason (rule 4 there)."""
    path = os.path.join(ROOT, "textures", "bench30", "selection.json")
    sel = json.load(open(path))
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
        with open(path, "w") as f:
            json.dump(sel, f, indent=1)
    print("bench30: %d materials ready, %d replaced" % (len(picks), len(sel["replacements"])))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "bench30":
        fetch_bench30()
        sys.exit(0)
    if what not in ("all", "astcenc", "materials"):
        raise SystemExit(__doc__)
    if what in ("all", "astcenc"):
        fetch_astcenc()
    if what in ("all", "materials"):
        fetch_materials()
