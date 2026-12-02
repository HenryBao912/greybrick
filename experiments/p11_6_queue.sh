#!/bin/zsh
# P11.6 chain with two decoders on eight materials, then P11.7 the command-line path and P11.8 the plane example.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY experiments/p11_6_chain.py hutong2k standin2k tiles101 ground054 woodfloor051 fabric061 rock035 bark012
$PY compress.py --material textures/hutong_wall/material.json --target-bpp 4.57 --mips --two-decoders --out out/
$PY compress.py --material textures/standin_bricks/material.json --target-bpp 4.57 --mips --two-decoders --out out/
$PY compress.py --material textures/hutong_wall/material.json --target-bpp 4.03 --weights fp16 --steps 64000 --two-decoders --out out/
$PY evaluate.py out/hutong_wall_Amip2_4.57bpp out/hutong_wall_A2_4.03bpp
$PY scripts/render_plane.py out/hutong_wall_Amip2_4.57bpp
$PY scripts/render_plane.py out/standin_bricks_Amip2_4.57bpp
