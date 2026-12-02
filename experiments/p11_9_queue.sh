#!/bin/zsh
# P11.9: train-for-the-policy weights, a 32,32 cheap decoder, a second seed, and the tiles with twice the steps.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
POLICY=1 OUT=1 $PY experiments/p11_6_chain.py hutong2k standin2k
AUX=32,32 OUT=1 $PY experiments/p11_6_chain.py hutong2k standin2k
SEED=1 $PY experiments/p11_6_chain.py hutong2k standin2k
AUX_WEIGHT=0.3 STEPS=128000 $PY experiments/p11_two_decoders.py 2k acg_tiles101
ALONE=1 STEPS=128000 $PY experiments/p11_two_decoders.py 2k acg_tiles101
for f in p11_6_chain_hutong2k_policy p11_6_chain_hutong2k_lw0.3_a32; do $PY scripts/render_plane.py out/$f r0792; done
for f in p11_6_chain_standin2k_policy p11_6_chain_standin2k_lw0.3_a32; do $PY scripts/render_plane.py out/$f r0793; done
