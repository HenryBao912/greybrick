#!/bin/zsh
# P15: every timing that needs an idle machine, one after the other. Start it only when nothing else is running.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
A=out/hutong_wall_Amip2_4.57bpp            # 64,64 and 16,16 decoders (decay 4 file)
B=out/hutong_wall_Amip2c32_d2_4.57bpp      # 64,64 and 32,32 decoders (the tool's default file)
echo "idle timings start $(date +%H:%M:%S)"
$PY scripts/chain_shader_bench.py quad $A 2>&1 | grep -v Warning
$PY scripts/chain_shader_bench.py quad $B 2>&1 | grep -v Warning
$PY scripts/chain_shader_bench.py cache $B 2>&1 | grep -v Warning
for move in walk run turn; do
  $PY scripts/cache_demo.py run $A $move 2>&1 | grep -v Warning
  $PY scripts/cache_demo.py run $B $move 2>&1 | grep -v Warning
done
echo "GPU timings done $(date +%H:%M:%S); load-time encodes on an idle CPU next"
EFFORTS=-fastest,-fast $PY experiments/p15_1_decode_on_load.py 2>&1 | grep -v Warning | cut -c1-160
echo "idle queue done $(date +%H:%M:%S)"
