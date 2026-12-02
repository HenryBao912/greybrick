#!/bin/sh
# P10.4: follow-ups once the eight-material mip run is done. One GPU job at a time.
set -e
PY=.venv/bin/python
# 1. Compression time through the command line, alone on the GPU, with the row-wise optimizer (compare r0509, 458 s).
$PY compress.py --material textures/hutong_wall/material.json --target-bpp 4.0 --weights fp16 --steps 64000 --out out/time_lazy_A_quality_2048
# 2. The small decoder with the mip chain on the two main materials.
$PY experiments/p10_3_mips.py ours hutong2k 8:96000:4:lb4:mobile
$PY experiments/p10_3_mips.py ours standin2k 8:96000:4:lb4:mobile
# 3. The 4K row with 4x the steps (it was undertrained: 62 passes over the texture).
$PY experiments/p10_1_lazy_adam.py 4k 256000
# 4. A second rate for the chain (5 channels) on the two main materials.
for m in hutong2k standin2k; do
  $PY experiments/p10_3_mips.py ours $m 5:96000:4:lb4
  $PY experiments/p10_3_mips.py astc_auto $m p10_3_mip_${m}_c5_s96k_d4_lb4
done
# 5. The small decoder with the mip chain on the other six, then the ASTC chains its table needs.
for m in woodfloor051 rock035 ground054 tiles101 bark012 fabric061; do
  $PY experiments/p10_3_mips.py ours $m 8:96000:4:lb4:mobile
done
for m in hutong2k standin2k woodfloor051 rock035 ground054 tiles101 bark012 fabric061; do
  $PY experiments/p10_3_mips.py astc_auto $m p10_3_mip_${m}_c8_s96k_d4_lb4_mobile
done
$PY scripts/mip_report.py 8 mobile
$PY scripts/mip_report.py 5
