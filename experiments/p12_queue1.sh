#!/bin/zsh
# P12.1: 32,32 cheap decoder on eight materials at 2048 (shared file, then alone). P12.2: far-level settings, two seeds, with plane renders.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ALL=(hutong standin acg_tiles101 acg_ground054 acg_woodfloor051 acg_fabric061 acg_rock035 acg_bark012)
AUX=32,32 AUX_WEIGHT=0.3 $PY experiments/p11_two_decoders.py 2k $ALL
ALONE=1 HIDDEN=32,32 $PY experiments/p11_two_decoders.py 2k $ALL
SEED=1 OUT=1 $PY experiments/p11_6_chain.py hutong2k standin2k
for seed in 0 1; do
  SEED=$seed AUX_FAR=1 OUT=1 $PY experiments/p11_6_chain.py hutong2k standin2k
  SEED=$seed DECAY=2 OUT=1 $PY experiments/p11_6_chain.py hutong2k standin2k
done
for f in out/p11_6_chain_hutong2k_lw0.3_seed1 out/p11_6_chain_hutong2k_far out/p11_6_chain_hutong2k_far_seed1 out/p11_6_chain_hutong2k_lw0.3_d2 out/p11_6_chain_hutong2k_lw0.3_d2_seed1; do $PY scripts/render_plane.py $f r0792; done
for f in out/p11_6_chain_standin2k_lw0.3_seed1 out/p11_6_chain_standin2k_far out/p11_6_chain_standin2k_far_seed1 out/p11_6_chain_standin2k_lw0.3_d2 out/p11_6_chain_standin2k_lw0.3_d2_seed1; do $PY scripts/render_plane.py $f r0793; done
