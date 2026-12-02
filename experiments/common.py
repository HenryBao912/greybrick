"""Shared helpers for the experiment scripts."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.run import run_configs  # noqa: E402,F401


def grid(div, ch, bits, concat=False):
    """One latent grid: resolution = texture / div, ch channels, bits per stored value."""
    return {"div": div, "ch": ch, "bits": bits, "concat": concat}


def cfg(name, grids, **kw):
    """Codec A config. Defaults: MLP 2x64 ReLU, 8,000 steps (set in Phase 1), cosine decay."""
    base = {"codec": "A", "name": name, "grids": grids, "hidden": [64, 64], "steps": 8000}
    base.update(kw)
    return base


# Quantization-aware training: noise during training, then freeze latents and tune the MLP for the last 5%.
QAT = {"noise": True, "finetune_frac": 0.05}
