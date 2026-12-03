# Third-party material

The MIT license in `LICENSE` covers the code and the documents in this repo. It does not cover the items below.

## Textures

The table lists the eight materials of the headline. The other `textures/acg_*/` folders hold only a `material.json` for the larger benchmark (`textures/bench30/selection.json`); their maps are ambientCG assets too, CC0 1.0, downloaded by `scripts/fetch_assets.py bench30` and not in the repo.

| Folder | What | Source | License |
|---|---|---|---|
| `textures/standin_bricks/` | Bricks059, 2K PNG pack | https://ambientcg.com/a/Bricks059 | CC0 1.0 |
| `textures/acg_bark012/` | Bark012, 2K PNG pack (downloaded by `scripts/fetch_assets.py`, not in the repo) | https://ambientcg.com/a/Bark012 | CC0 1.0 |
| `textures/acg_fabric061/` | Fabric061, same | https://ambientcg.com/a/Fabric061 | CC0 1.0 |
| `textures/acg_ground054/` | Ground054, same | https://ambientcg.com/a/Ground054 | CC0 1.0 |
| `textures/acg_rock035/` | Rock035, same | https://ambientcg.com/a/Rock035 | CC0 1.0 |
| `textures/acg_tiles101/` | Tiles101, same | https://ambientcg.com/a/Tiles101 | CC0 1.0 |
| `textures/acg_woodfloor051/` | WoodFloor051, same | https://ambientcg.com/a/WoodFloor051 | CC0 1.0 |
| `textures/hutong_wall/` | BrickWall08, a brick wall surface from my Unreal scene "Hutong After Rain", downsampled from 8K to 2K | scene asset | not covered by the MIT license; see the note below |

**The hutong wall.** The maps in `textures/hutong_wall/` (five PNG files: the normal map is there in both conventions) are in the repo so that the headline material can be re-run. The same surface is in the files made from it: the pictures in `results/figures/` and `docs/figures/` that show it, and the compressed copies in `unity/Assets/StreamingAssets/hutong_wall/` (the codec A file and the ASTC files). They are here for research and comparison only. If you hold rights to this surface and want it removed, open an issue.

The 8K source and the 4K maps are not in the repo. `textures/hutong_wall_4k/material.json` is kept as the record of the 4K runs, which cannot be repeated from this repo.

## Tools

| Tool | Use | Source | License |
|---|---|---|---|
| astcenc 5.7.1 | The ASTC baseline. Downloaded by `scripts/fetch_assets.py` to `tools/`, not in the repo | https://github.com/ARM-software/astc-encoder | Apache 2.0 |
| PyTorch, NumPy, Pillow, Matplotlib | Training, evaluation, figures. Installed from `requirements.txt` | their own projects | their own licenses |
| Unity 6000.3.14f1 | The engine demo in `unity/`. The repo has the project's own files only | https://unity.com | Unity's terms |

The `.astc` files in `unity/Assets/StreamingAssets/hutong_wall/` were written by astcenc from the hutong wall maps.
