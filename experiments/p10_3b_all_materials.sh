#!/bin/sh
# P10.3b: the mip chain codec (8 channels, 4-bit small grids) on all eight materials at 2048,
# then the two ASTC chains each table row needs. Order fixed before any result (same as P9).
set -e
PY=.venv/bin/python
for m in standin2k woodfloor051 rock035 ground054 tiles101 bark012 fabric061; do
  $PY experiments/p10_3_mips.py ours $m 8:96000:4:lb4
done
for m in hutong2k standin2k woodfloor051 rock035 ground054 tiles101 bark012 fabric061; do
  $PY experiments/p10_3_mips.py astc_auto $m p10_3_mip_${m}_c8_s96k_d4_lb4
done
$PY scripts/mip_report.py
