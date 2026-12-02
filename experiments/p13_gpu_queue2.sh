#!/bin/zsh
# Extended session, GPU: seed 2 of the chain (P13.2b), then seed 1 of the two-decoder file on six materials (P13.7).
# Starts when the last seed-1 training run is in results/runs.jsonl (a file check, not a process-name match).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
i=0
until grep -q '"name": "p12_6_chain_bark012_d2_seed1"' results/runs.jsonl; do
  i=$((i+1)); if [ $i -gt 200 ]; then echo "GAVE UP waiting for seed 1 at $(date +%H:%M:%S)"; exit 1; fi
  sleep 30
done
echo "seed 1 training done, starting seed 2 at $(date +%H:%M:%S)"
ALL=(hutong2k standin2k tiles101 ground054 woodfloor051 fabric061 rock035 bark012)
for decay in 4 2; do SEED=2 $PY experiments/p12_6_chain_decay.py $decay $ALL; done
SEED=1 AUX=32,32 AUX_WEIGHT=0.3 $PY experiments/p11_two_decoders.py 2k hutong acg_tiles101 acg_ground054 acg_fabric061 acg_rock035 acg_bark012
echo "GPU work done at $(date +%H:%M:%S)"
for decay in 4 2; do for k in $ALL; do $PY experiments/p10_3_mips.py astc_auto $k p12_6_chain_${k}_d${decay}_seed2; done; done
$PY scripts/p13_seeds_report.py render 2
echo "queue 2 done at $(date +%H:%M:%S)"
