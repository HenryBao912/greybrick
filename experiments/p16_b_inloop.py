"""P16: codec B (latents stored as ASTC and filtered by the hardware) trained with the real ASTC encoder in the loop.

Usage: p16_b_inloop.py MATERIAL...        hutong2k | standin2k | hutong1k | one of the six ambientCG names
Env:   BLOCK (default 4x4), DIV (grid divisor, default 2), CH (latent channels, default 8), STEPS (default 32000),
       EVERY (steps between two ASTC rounds, default 200), WARM (free steps before the first round, default 2000),
       FILTERED=1 (train on lookups between texels, as P3.4), HIDDEN (default 16,16), SEED
Night one (Phase 3) found: latents trained freely are destroyed by ASTC (8.8 dB lost), and latents trained inside a
"one line per block" model survive but are limited by that model. The best codec B was level with ASTC.
Not tried then: keep the latents free, but show the decoder ASTC's real output all through training.
Every EVERY steps each latent texture is encoded and decoded by astcenc. The difference (decoded - latent) is kept and
added to the latents in the forward pass until the next round. So the decoder always trains on (almost) what ASTC
will store, with all of ASTC's block modes, while the gradient still reaches the free latents: a straight-through
estimate (直通估计) with the real encoder as the quantizer.
At the end the latents ARE the output of astcenc -thorough, the MLP is fine-tuned on them alone, and the row is
scored by the same code as every other codec B row (ntc.run.score): 2048, mip 0 only.
"""
import math
import os
import sys
import time

import numpy as np
import torch

from best import HUTONG_2K, STANDIN_2K

sys.path.insert(0, ".")
from ntc import astc, filtered  # noqa: E402
from ntc.model import Codec, sample_grid  # noqa: E402
from ntc.run import DEFAULTS, device, get_material, score  # noqa: E402
from ntc.train import train  # noqa: E402

MATERIALS = {"hutong2k": HUTONG_2K, "standin2k": STANDIN_2K,
             "hutong1k": {"material": "textures/hutong_wall/material.json", "size": 1024}}
for extra in ["woodfloor051", "rock035", "ground054", "tiles101", "bark012", "fabric061"]:
    MATERIALS[extra] = {"material": "textures/acg_%s/material.json" % extra, "size": None}
BLOCK, DIV, CH = os.environ.get("BLOCK", "4x4"), float(os.environ.get("DIV", "2")), int(os.environ.get("CH", "8"))
STEPS, EVERY, WARM = (int(os.environ.get(k, d)) for k, d in (("STEPS", "32000"), ("EVERY", "200"), ("WARM", "2000")))
FILTERED, SEED = os.environ.get("FILTERED") == "1", int(os.environ.get("SEED", "0"))
HIDDEN = [int(v) for v in os.environ.get("HIDDEN", "16,16").split(",")]


class InLoopCodec(Codec):
    """Codec with free 8-bit latents; the decoder reads latent + (what ASTC changed at the last round)."""

    def latent(self, i):
        return self.grids[i] + self.resid[i]


@torch.no_grad()
def astc_round(model, effort, workdir):
    """Encode and decode every latent texture with astcenc; remember what it changed. Returns the ASTC bits."""
    bits = 0
    for i, g in enumerate(model.grids):
        g8 = np.round(g.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        decoded = []
        for t in range(g8.shape[-1] // 4):                 # 4 latent channels per RGBA texture, linear profile
            dec, b = astc.roundtrip(np.ascontiguousarray(g8[..., 4 * t:4 * t + 4]), BLOCK, "linear", workdir, "latent_g%d_t%d" % (i, t), effort)
            decoded.append(dec)
            bits += b
        model.resid[i] = torch.from_numpy(np.concatenate(decoded, axis=-1)).float().to(g.device) / 255.0 - g
    return bits


def run(key):
    div = int(DIV) if DIV == int(DIV) else DIV
    name = "p16_B_inloop_%s_d%gc%d_%s%s%s" % (key, DIV, CH, BLOCK, "_filt" if FILTERED else "", "_seed%d" % SEED if SEED else "")
    cfg = {**DEFAULTS, **MATERIALS[key], "name": name, "codec": "B", "grids": [{"div": div, "ch": CH, "bits": 8, "concat": False}],
           "hidden": HIDDEN, "act": "hardgelu", "steps": STEPS, "batch": 16384, "lr_grid": 0.03, "lr_mlp": 0.005, "seed": SEED,
           "astc_block": BLOCK, "astc_every": EVERY, "astc_warm": WARM, "train_filtered": FILTERED}
    ref = get_material(cfg["material"], cfg["size"])
    h, w, _ = ref.shape
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = device()
    model = InLoopCodec(cfg, h, w).to(dev)
    model.resid = [torch.zeros_like(g.data) for g in model.grids]
    target = torch.from_numpy(ref.reshape(-1, 8)).to(dev).float() / 255.0
    opt = torch.optim.Adam([{"params": list(model.grids), "lr": cfg["lr_grid"]}, {"params": model.mlp.parameters(), "lr": cfg["lr_mlp"]}])
    work = "runs_cache/p16_%s" % name
    t0 = time.time()
    model.train()
    for step in range(STEPS):
        scale = 0.5 * (1.0 + math.cos(math.pi * step / STEPS))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = cfg["lr_grid"] * scale, cfg["lr_mlp"] * scale
        if step >= WARM and (step - WARM) % EVERY == 0:
            astc_round(model, "-fast", work)               # a cheap effort inside the loop; -thorough at the end
        idx = torch.randint(0, h * w, (cfg["batch"],), device=dev)
        if FILTERED:                                        # between texels, against the bilinear-filtered reference (P3.4)
            xf = (idx % w).float() + torch.rand(cfg["batch"], device=dev) - 0.5
            yf = (idx // w).float() + torch.rand(cfg["batch"], device=dev) - 0.5
            pred, goal = model(xf, yf), sample_grid(target.view(h, w, -1), xf, yf, concat=False)
        else:
            pred, goal = model(idx % w, idx // w), target[idx]
        loss = ((pred - goal) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.clamp_latents()
    bits = astc_round(model, "-thorough", work)
    with torch.no_grad():
        for i, g in enumerate(model.grids):                 # the shipped latents are exactly what astcenc decoded
            g.copy_(g + model.resid[i])
            model.resid[i].zero_()
            g.requires_grad_(False)
    model.frozen = True
    train(model, target, {**cfg, "steps": 2000, "lr_mlp": 0.002, "train_filtered": FILTERED})   # the MLP adapts to the final latents
    if dev.type == "mps":
        torch.mps.synchronize()
    score(model, ref, cfg, time.time() - t0, {"stage": "ASTC in the loop, MLP fine-tuned", "texture_fetches": CH // 4,
                                               "filtered_1tap_psnr": filtered.one_tap(model, ref)}, latent_bits=bits)


for key in sys.argv[1:]:
    run(key)
