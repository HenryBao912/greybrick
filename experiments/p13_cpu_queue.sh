#!/bin/zsh
# Extended session, CPU only (run at low priority beside the GPU training): the exhaustive ASTC frontier, then two more cameras.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY experiments/p13_5_exhaustive_frontier.py
echo "frontier done at $(date +%H:%M:%S)"
$PY scripts/p13_6_cameras.py render
echo "cameras done at $(date +%H:%M:%S)"
