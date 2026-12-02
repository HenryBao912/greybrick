"""Phase 1: ASTC with the best block size per texture (run after p1_astc.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.frontier import run_frontier  # noqa: E402

run_frontier("textures/hutong_wall/material.json", 1024)
