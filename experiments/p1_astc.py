"""Phase 1: the ASTC rate-distortion curve on the sweep material (hutong wall, 1024)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.baseline import run_astc_curve  # noqa: E402

run_astc_curve("textures/hutong_wall/material.json", 1024)
