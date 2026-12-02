#!/bin/zsh
# Morning sequence: wait until the CPU-only ASTC check is done, time the chain shader on an idle machine, then run the seed queue.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while pgrep -f p13_1b_exhaustive_claims > /dev/null; do sleep 10; done
echo "idle at $(date +%H:%M:%S)"
$PY scripts/chain_shader_bench.py run out/hutong_wall_Amip2_4.57bpp 50
$PY scripts/chain_shader_bench.py run out/hutong_wall_Amip2c32_d2_4.57bpp 50
echo "shader done at $(date +%H:%M:%S)"
experiments/p13_seeds_queue.sh
