"""Download the reserve materials of textures/bench30/selection.json, for the test of experiments/p20_reserves.py.

    python scripts/fetch_reserves.py

The reserves are the materials that scripts/select_materials.py drew after the 30 picks. No method has compressed them.
For each reserve, in the order of the selection file: the 2K-PNG pack of ambientcg.com, with the checks of the picks
(fetch_one of scripts/fetch_assets.py: the pack holds the four maps, and each map is 2048x2048).
A reserve that fails a check is dropped. Nothing replaces it, and the selection file is not changed.

Writes textures/bench30/reserves_download.json: every reserve with "ok" or with the reason it was dropped. The file has
no date and no machine name, so that two computers write the same file. If the file is there and this run gives another
result, the script stops and changes nothing. A download error (network) also stops the script: it is not a reason to
drop a material. Run the script again.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_assets import ROOT, fetch_one  # noqa: E402

SELECTION = os.path.join(ROOT, "textures", "bench30", "selection.json")
RESULT = os.path.join(ROOT, "textures", "bench30", "reserves_download.json")


def main():
    reserves = json.load(open(SELECTION))["reserves"]
    rows = []
    for asset in reserves:
        print("%s: fetching" % asset, flush=True)
        reason = fetch_one(asset, os.path.join(ROOT, "textures", "acg_" + asset.lower()))
        rows.append({"asset": asset, "status": "ok"} if reason is None else {"asset": asset, "status": "dropped", "reason": reason})
        if reason is not None:
            print("%s: dropped, because %s" % (asset, reason), flush=True)
    result = {"what": "The reserves of textures/bench30/selection.json, in its order, after the download checks of "
                      "scripts/fetch_reserves.py. A dropped reserve is not replaced.",
              "checks": "the 2K-PNG pack holds Color, NormalGL, Roughness and AmbientOcclusion, and each is 2048x2048",
              "reserves": rows}
    if os.path.exists(RESULT):
        before = json.load(open(RESULT))
        if before != result:
            raise SystemExit("%s is there with another result. Nothing was written. Before: %s. Now: %s." % (
                os.path.relpath(RESULT, ROOT), json.dumps(before["reserves"]), json.dumps(rows)))
        print("reserves: the result is the one of %s" % os.path.relpath(RESULT, ROOT))
    else:
        with open(RESULT, "w", newline="\n") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
    ok = [r["asset"] for r in rows if r["status"] == "ok"]
    print("reserves: %d of %d ready, %d dropped" % (len(ok), len(rows), len(rows) - len(ok)))


if __name__ == "__main__":
    main()
