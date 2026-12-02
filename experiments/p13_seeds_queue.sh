#!/bin/zsh
# P13.2: seed 1 (seed 2 was dropped for time) of the headline chain recipe on all eight materials, decay 4 and decay 2, then ASTC chains and filtered views.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ALL=(hutong2k standin2k tiles101 ground054 woodfloor051 fabric061 rock035 bark012)
for seed in 1; do
  for decay in 4 2; do SEED=$seed $PY experiments/p12_6_chain_decay.py $decay $ALL; done
done
for seed in 1; do for decay in 4 2; do for k in $ALL; do
  $PY experiments/p10_3_mips.py astc_auto $k p12_6_chain_${k}_d${decay}_seed${seed}
done; done; done
$PY scripts/p13_seeds_report.py render
