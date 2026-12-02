"""Phase 4: MLP weight quantization, FP32 -> FP16 -> INT8, post-training vs quantization-aware.

For each decoder preset: train once in FP32, then
  ptq_fp16 / ptq_int8 : just round the trained weights (post-training quantization)
  qat_int8            : keep training the MLP for 4,000 steps while the forward pass uses the
                        rounded weights (straight-through estimator), then round
Latents are untouched (already 2-bit). Only the weight bits change, so bpp drops a little.
"""
import copy
import sys

import torch
from best import GRIDS, KW, MODEL, TRAIN
from common import cfg

sys.path.insert(0, ".")
from ntc import quant  # noqa: E402
from ntc.run import build_and_train, score  # noqa: E402
from ntc.train import train  # noqa: E402

PRESETS = {"quality": [64, 64], "mobile": [16, 16]}
for key in sys.argv[1:] or list(PRESETS):
    c = cfg("p4_" + key, GRIDS, **{**MODEL, **KW, **TRAIN, "hidden": PRESETS[key], "act": "hardgelu"})
    model, ref, seconds, c = build_and_train(c)
    target = torch.from_numpy(ref.reshape(-1, 8)).to(model.grids[0].device).float() / 255.0
    score(model, ref, {**c, "name": c["name"] + "_fp32"}, seconds)
    for mode in ("fp16", "int8"):
        m = copy.deepcopy(model)
        quant.quantize_mlp_(m.mlp, mode)
        score(m, ref, {**c, "name": "%s_ptq_%s" % (c["name"], mode), "weight_mode": mode}, seconds)
    m = copy.deepcopy(model)
    quant.set_mode(m.mlp, "int8")
    extra = train(m, target, {**c, "steps": 4000, "lr_mlp": 0.001})  # latents are frozen, only the MLP moves
    quant.set_mode(m.mlp, "fp32")
    quant.quantize_mlp_(m.mlp, "int8")
    score(m, ref, {**c, "name": c["name"] + "_qat_int8", "weight_mode": "int8"}, seconds + extra)
