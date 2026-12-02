"""MLP weight quantization, written by hand: FP32 -> FP16 -> INT8.

INT8 is symmetric and per tensor: scale = max|w| / 127, q = round(w / scale), w' = q * scale.
"Symmetric" means zero maps to zero and the range is [-127, 127], so no zero-point is stored.
"""
import torch
import torch.nn as nn


def quantize_int8(w):
    """Float tensor -> (int8 tensor, scale). One scale for the whole tensor."""
    scale = w.abs().max().clamp(min=1e-12) / 127.0
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q, scale):
    return q.float() * scale


def fake_quant_int8(w):
    """The value the decoder will really use after INT8 storage, as a float tensor."""
    q, scale = quantize_int8(w)
    return dequantize_int8(q, scale)


def fake_quant_int8_per_neuron(w):
    """INT8 with one scale per output neuron (per row of the weight matrix) instead of one per tensor.

    With one scale per tensor, a single large weight sets the step size for all the others.
    Per row, each neuron uses its own range. Cost: one stored scale per neuron.
    """
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return torch.round(w / scale).clamp(-127, 127) * scale


def fake_quant_fp16(w):
    return w.half().float()


FAKE = {"fp32": lambda w: w, "fp16": fake_quant_fp16, "int8": fake_quant_int8}
BITS = {"fp32": 32, "fp16": 16, "int8": 8}


class QLinear(nn.Linear):
    """Linear layer that can train through weight quantization.

    Rounding has zero gradient almost everywhere, so training through it directly would stall.
    Straight-through estimator (直通估计器): use the rounded weights in the forward pass,
    but pass the gradient to the full-precision weights as if rounding were the identity.
    """
    mode = "fp32"

    def forward(self, x):
        if self.mode == "fp32":
            return super().forward(x)
        f = FAKE[self.mode]
        w = self.weight + (f(self.weight) - self.weight).detach()
        b = self.bias + (f(self.bias) - self.bias).detach()
        return nn.functional.linear(x, w, b)


@torch.no_grad()
def quantize_mlp_(mlp, mode):
    """Post-training quantization (训练后量化): overwrite the weights with their stored values."""
    for m in mlp:
        if isinstance(m, nn.Linear):
            m.weight.copy_(FAKE[mode](m.weight))
            m.bias.copy_(FAKE[mode](m.bias))


def mlp_bits(mlp, mode):
    """Stored bits: every weight and bias at the mode's width, plus one FP32 scale per tensor for INT8."""
    tensors = [p for p in mlp.parameters()]
    bits = sum(p.numel() for p in tensors) * BITS[mode]
    return bits + (32 * len(tensors) if mode == "int8" else 0)


def set_mode(mlp, mode):
    """Switch every layer between plain FP32 and training through quantization."""
    for m in mlp:
        if isinstance(m, QLinear):
            m.mode = mode
