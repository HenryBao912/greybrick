#!/bin/zsh
# P13.8: the headline recipe (decay 2) with twice the steps on eight materials. Starts when the last GPU run of the
# previous queue (the two-decoder seed run on the bark) is in results/runs.jsonl. A file check, not a process-name match.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
i=0
until grep -q '"name": "p11_two_acg_bark0122k_a32_32_lw0.3_seed1_small"' results/runs.jsonl; do
  i=$((i+1)); if [ $i -gt 240 ]; then echo "GAVE UP waiting at $(date +%H:%M:%S)"; exit 1; fi
  sleep 30
done
echo "starting the 192k-step runs at $(date +%H:%M:%S)"
STEPS=192000 $PY experiments/p12_6_chain_decay.py 2 hutong2k standin2k tiles101 ground054 woodfloor051 fabric061 rock035 bark012
echo "192k-step runs done at $(date +%H:%M:%S)"
