#!/bin/zsh
# Evening: P14.1 second seed of the default two-decoder chain file, P14.2 the headline recipe at 5 and 12 channels.
# Starts when the last run of P13.8 is in results/runs.jsonl (a file check, not a process-name match).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
i=0
until grep -q '"name": "p12_6_chain_bark012_d2_s192k"' results/runs.jsonl; do
  i=$((i+1)); if [ $i -gt 400 ]; then echo "GAVE UP waiting at $(date +%H:%M:%S)"; exit 1; fi
  sleep 30
done
echo "starting the evening queue at $(date +%H:%M:%S)"
ALL=(hutong2k standin2k tiles101 ground054 woodfloor051 fabric061 rock035 bark012)
SEED=1 AUX=32,32 DECAY=2 OUT=1 $PY experiments/p11_6_chain.py $ALL
CH=5 $PY experiments/p12_6_chain_decay.py 2 $ALL
CH=12 $PY experiments/p12_6_chain_decay.py 2 $ALL
echo "GPU work done at $(date +%H:%M:%S)"
SAME() { $PY -c "import json,sys; print({r['material']: r['astc_same_bits'] for r in json.load(open('results/mip_report.json'))}[sys.argv[1]])" $1 }
for pair in hutong2k:hutong_wall standin2k:standin_bricks tiles101:acg_tiles101 ground054:acg_ground054 woodfloor051:acg_woodfloor051 fabric061:acg_fabric061 rock035:acg_rock035 bark012:acg_bark012; do
  $PY scripts/render_plane_trilinear.py out/p11_6_chain_${pair%%:*}_lw0.3_a32_d2_seed1 $(SAME ${pair##*:})
done
echo "evening queue done at $(date +%H:%M:%S)"
