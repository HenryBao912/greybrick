#!/bin/zsh
# P11.4: trade curve point at weight 0.1, and a 32,32 cheap decoder (with its "alone" reference). 1024, two materials.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUX_WEIGHT=0.1 $PY experiments/p11_two_decoders.py pilot
AUX=32,32 AUX_WEIGHT=0.3 $PY experiments/p11_two_decoders.py pilot
AUX=32,32 DETACH=1 $PY experiments/p11_two_decoders.py pilot
$PY experiments/p11_alone32.py
