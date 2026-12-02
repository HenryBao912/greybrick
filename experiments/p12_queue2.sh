#!/bin/zsh
# P12.5 seeds for the 32,32 cheap decoder on the weak materials; a 32,32 file for the shader; P12.6 chains at decay 4 and 2 with renders.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for seed in 1 2; do SEED=$seed AUX=32,32 AUX_WEIGHT=0.3 $PY experiments/p11_two_decoders.py 2k standin acg_woodfloor051; done
$PY compress.py --material textures/hutong_wall/material.json --target-bpp 4.03 --weights fp16 --steps 64000 --two-decoders --cheap 32 --out out/
ALL=(hutong2k standin2k tiles101 ground054 woodfloor051 fabric061 rock035 bark012)
$PY experiments/p12_6_chain_decay.py 4 $ALL
$PY experiments/p12_6_chain_decay.py 2 $ALL
for k in $ALL; do $PY experiments/p10_3_mips.py astc_auto $k p12_6_chain_${k}_d2; done
$PY scripts/p12_6_report.py render
$PY scripts/shader_bench.py export out/hutong_wall_A2c32_4.03bpp
$PY scripts/shader_bench.py run out/hutong_wall_A2c32_4.03bpp 50
