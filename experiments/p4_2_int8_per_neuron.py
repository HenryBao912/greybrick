"""Hypothesis: one INT8 scale per output neuron removes most of the small decoder's INT8 loss, with no retraining.

Phase 4 (P4.1) used one scale per tensor and the 16,16 decoder lost 3.2 dB post-training.
This loads trained decoders from compress.py folders (FP16 weights) and rounds the weights three ways:
  fp16         as stored (the reference)
  int8_tensor  one scale per tensor, as in Phase 4
  int8_neuron  one scale per output neuron for the weight matrices; biases as in int8_tensor
Post-training only, on the CPU. Bits: 8 per weight, plus 32 per stored scale.
Usage: p4_2_int8_per_neuron.py LABEL=FOLDER [LABEL=FOLDER ...]
"""
import json
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from ntc import container, metrics, quant  # noqa: E402
from ntc.data import load_material, material_tag  # noqa: E402
from ntc.run import log_run, summary_line  # noqa: E402


def rounded(model, mode):
    """Overwrite the MLP weights with their rounded values. Returns the stored bits of the MLP."""
    layers = [m for m in model.mlp if isinstance(m, nn.Linear)]
    count = sum(p.numel() for p in model.mlp.parameters())
    if mode == "fp16":
        return count * 16
    scales = 0
    with torch.no_grad():
        for m in layers:
            per_neuron = mode == "int8_neuron"
            m.weight.copy_(quant.fake_quant_int8_per_neuron(m.weight) if per_neuron else quant.fake_quant_int8(m.weight))
            m.bias.copy_(quant.fake_quant_int8(m.bias))
            scales += (m.weight.shape[0] if per_neuron else 1) + 1  # weight scales + one bias scale
    return count * 8 + scales * 32


for spec in sys.argv[1:]:
    label, folder = spec.split("=", 1)
    cfg = json.load(open(os.path.join(folder, "header.json")))["cfg"]
    ref = load_material(cfg["material"], cfg.get("size"))[0]
    h, w, _ = ref.shape
    for mode in ("fp16", "int8_tensor", "int8_neuron"):
        model = container.load(folder)  # fresh copy of the FP16 decoder every time
        bits = model.latent_bits() + rounded(model, mode)
        rec = {"method": "ours", "codec": "A", "name": "p4_2_%s_%s" % (label, mode), "material": material_tag(cfg["material"]),
               "resolution": h, "mip": "0 only", "device": "cpu", "seed": cfg["seed"], "bits": bits, "bytes": bits / 8,
               "bpp": metrics.bpp(bits, h, w), "mlp_madds": model.mlp_madds(), "seconds": 0.0,
               "measured_from": "decoder loaded from " + folder, **metrics.evaluate(ref, model.decode_image()),
               "config": {**cfg, "weight_mode": mode}}
        rec["run_id"] = log_run(rec)
        print(summary_line(rec), flush=True)
