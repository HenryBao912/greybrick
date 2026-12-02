#!/bin/zsh
# P15.4: the self-contained cache loop on three camera moves. GPU timings: start it only when nothing else is running.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
A=out/hutong_wall_Amip2_4.57bpp            # 64,64 and 16,16 decoders
B=out/hutong_wall_Amip2c32_d2_4.57bpp      # 64,64 and 32,32 decoders (the tool's default file)
echo "loop timings start $(date +%H:%M:%S)"
for move in walk run turn; do
  $PY scripts/cache_demo.py loop $B $move 32 2>&1 | grep -v Warning
  $PY scripts/cache_demo.py loop $A $move 32 2>&1 | grep -v Warning
done
$PY scripts/cache_demo.py loop $B run 16 2>&1 | grep -v Warning      # a smaller budget
$PY scripts/cache_demo.py loop $B run 64 2>&1 | grep -v Warning      # a larger budget
echo "loop timings done $(date +%H:%M:%S)"
