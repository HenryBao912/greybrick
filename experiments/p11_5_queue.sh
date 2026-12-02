#!/bin/zsh
# P11.5: two decoders (64,64 + 16,16) on one set of latents, 2048, eight materials, then two more seeds on two materials.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export AUX_WEIGHT=0.3
$PY experiments/p11_two_decoders.py 2k hutong standin acg_tiles101 acg_ground054 acg_woodfloor051 acg_fabric061 acg_rock035 acg_bark012
SEED=1 $PY experiments/p11_two_decoders.py 2k hutong standin
SEED=2 $PY experiments/p11_two_decoders.py 2k hutong standin
