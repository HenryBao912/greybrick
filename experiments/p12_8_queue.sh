#!/bin/zsh
# P12.8: the default recipe (chain, two decoders 64,64 + 32,32, decay 2) on eight materials through compress.py, then filtered views.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for m in hutong_wall standin_bricks acg_tiles101 acg_ground054 acg_woodfloor051 acg_fabric061 acg_rock035 acg_bark012; do
  $PY compress.py --material textures/$m/material.json --target-bpp 4.57 --mips --two-decoders --out out/
done
$PY scripts/final_recipe_report.py render
