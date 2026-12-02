"""Phase 2 item 2: where to spend a fixed 4.0 bpp of latents: bit depth, channels or grid resolution.

All rows use quantization-aware training (noise) and the freeze-then-fine-tune ending,
except the first, which is the Phase 1 baseline (round after training) for reference.
Hypothesis (from NVIDIA NTC): many channels at 2 to 4 bits beat few channels at 8 bits.
"""
from common import QAT, cfg, grid, run_configs

run_configs([
    cfg("p2_2_d4c8b8_noqat", [grid(4, 8, 8)]),
    cfg("p2_2_d4c8b8", [grid(4, 8, 8)], **QAT),
    cfg("p2_2_d4c16b4", [grid(4, 16, 4)], **QAT),
    cfg("p2_2_d4c32b2", [grid(4, 32, 2)], **QAT),
    # Same bits, but spent on a finer grid instead of more channels.
    cfg("p2_2_d2c2b8", [grid(2, 2, 8)], **QAT),
    cfg("p2_2_d2c4b4", [grid(2, 4, 4)], **QAT),
    cfg("p2_2_d2c8b2", [grid(2, 8, 2)], **QAT),
    cfg("p2_2_d1c2b2", [grid(1, 2, 2)], **QAT),
    # Ablation of the ending: noise only, no freeze-and-fine-tune.
    cfg("p2_2_d4c16b4_noise_only", [grid(4, 16, 4)], noise=True),
    cfg("p2_2_d4c16b4_finetune_only", [grid(4, 16, 4)], finetune_frac=0.05),
])
