"""Nested decoder (嵌套解码器), P11: the first `width` units of every hidden layer are a decoder too.

A 64,64 MLP holds a 16,16 MLP in its top-left corner: rows and columns 0..15 of each weight
matrix. Training asks both to reproduce the texture from the SAME latents, so one file can be
decoded at two costs. Nothing is added to the file: the small decoder is a slice of the big one.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def decode_slim(mlp, feats, width):
    """Run only the first `width` hidden units of each layer of `mlp` (an nn.Sequential of Linear + activation).

    The first layer keeps all its inputs and the last layer keeps all its outputs.
    """
    linears = [i for i, m in enumerate(mlp) if isinstance(m, nn.Linear)]
    h, n_in = feats, feats.shape[1]
    for pos, i in enumerate(linears):
        layer, last = mlp[i], pos == len(linears) - 1
        n_out = layer.out_features if last else width
        h = F.linear(h, layer.weight[:n_out, :n_in], layer.bias[:n_out])
        if not last:
            h = mlp[i + 1](h)  # the activation that follows this layer
        n_in = n_out
    return h


def slim_madds(mlp, width):
    """Multiply-adds per texel when decoding at `width`."""
    linears = [m for m in mlp if isinstance(m, nn.Linear)]
    sizes = [linears[0].in_features] + [width] * (len(linears) - 1) + [linears[-1].out_features]
    return sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))


def zero_upper_(mlp, width):
    """Progressive layout: between hidden layers, units 0..width-1 may only read units 0..width-1.

    Called after every optimizer step, so those weights stay exactly 0. The small decoder's
    hidden values are then the same numbers the full decoder computes, and a shader can run
    the small part first and add the other units only where it wants full quality.
    """
    linears = [m for m in mlp if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for layer in linears[1:-1]:
            layer.weight[:width, width:] = 0.0


def tri_madds(mlp, width):
    """Multiply-adds of the full decoder in the progressive layout (the zeroed weights cost nothing)."""
    linears = [m for m in mlp if isinstance(m, nn.Linear)]
    full = sum(m.in_features * m.out_features for m in linears)
    return full - sum(width * (m.in_features - width) for m in linears[1:-1])
