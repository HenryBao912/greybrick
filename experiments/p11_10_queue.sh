#!/bin/zsh
# P11.10: the trade at 2048 (weight 1, detached). P11.11: 5 and 12 channels at weight 0.3.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUX_WEIGHT=1 $PY experiments/p11_two_decoders.py 2k hutong standin
DETACH=1 $PY experiments/p11_two_decoders.py 2k hutong standin
CH=5 AUX_WEIGHT=0.3 $PY experiments/p11_two_decoders.py 2k hutong standin
CH=12 AUX_WEIGHT=0.3 $PY experiments/p11_two_decoders.py 2k hutong standin
