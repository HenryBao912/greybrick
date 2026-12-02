"""Codec B, "latents in ASTC": the latent grids are stored as ordinary ASTC textures.

A phone already decodes and bilinear-filters ASTC in hardware. So the shader only has to
fetch a few latent textures and run a very small MLP. ASTC is the container here.

Pipeline:
  1. train latents (8-bit, 4 channels per texture) + small MLP, as in codec A
  2. compress every latent texture with astcenc, decompress it
  3. freeze the decoded latents, fine-tune only the MLP so it adapts to ASTC's error
"""
import copy
import time

import numpy as np
import torch

from ntc import astc, filtered
from ntc.run import build_and_train, score
from ntc.train import train


def astc_latents(model, block, workdir):
    """Replace every grid by its ASTC round trip. Returns the total ASTC bits."""
    total_bits = 0
    for i, g in enumerate(model.grids):
        g_u8 = np.round(g.detach().cpu().numpy() * 255.0).astype(np.uint8)  # latents are already 8-bit levels
        assert g_u8.shape[-1] % 4 == 0, "codec B stores 4 latent channels per RGBA texture"
        decoded = []
        for t in range(g_u8.shape[-1] // 4):
            tex = np.ascontiguousarray(g_u8[..., 4 * t:4 * t + 4])
            # Linear profile: latents are plain numbers, not colors, so no sRGB curve.
            dec, bits = astc.roundtrip(tex, block, "linear", workdir, "latent_g%d_t%d" % (i, t))
            decoded.append(dec)
            total_bits += bits
        new = torch.from_numpy(np.concatenate(decoded, axis=-1)).float() / 255.0
        with torch.no_grad():
            g.copy_(new.to(g.device))
    return total_bits


def unfreeze(model):
    """Let the latents train again (used by the second round)."""
    model.frozen = False
    for g in model.grids:
        g.requires_grad_(True)


def run_b(cfg, blocks, finetune_steps=2000, workdir="runs_cache/codec_b", rounds=0, round_steps=2000, anchor_weight=0.1):
    """Train once, then for each ASTC block size: compress latents, fine-tune the MLP, log.

    Logs these rows so the cost of each step is visible:
      <name>_raw            latents stored as raw 8-bit (no ASTC), the upper bound for B
      <name>_<block>_noft   after ASTC, MLP not adapted
      <name>_<block>        after ASTC and MLP fine-tune (the real codec B)
      <name>_<block>_r<k>   after k extra rounds (optional): train latents and MLP together with a
                            penalty that keeps latents near their ASTC-decoded values, compress
                            again, fine-tune the MLP again
    """
    model, ref, seconds, cfg = build_and_train({**cfg, "codec": "B"})
    target = torch.from_numpy(ref.reshape(-1, 8)).to(model.grids[0].device).float() / 255.0
    # One fetch per RGBA latent texture. Bilinear is done by the texture unit; concat needs 4 point fetches.
    fetches = sum(g["ch"] // 4 * (4 if g.get("concat") else 1) for g in cfg["grids"])
    recs = [score(model, ref, {**cfg, "name": cfg["name"] + "_raw"}, seconds, {"stage": "raw 8-bit latents", "texture_fetches": fetches})[0]]
    ft_cfg = {**cfg, "steps": finetune_steps, "lr_mlp": cfg.get("ft_lr_mlp", 0.002)}
    for block in blocks:
        m = copy.deepcopy(model)
        t0 = time.time()
        bits = astc_latents(m, block, workdir)
        extra = {"astc_block": block, "texture_fetches": fetches}
        name = "%s_%s" % (cfg["name"], block)
        recs.append(score(m, ref, {**cfg, "name": name + "_noft"}, seconds + time.time() - t0,
                          {**extra, "stage": "ASTC latents, MLP not adapted"}, latent_bits=bits)[0])
        # Latents stay fixed (model is frozen); only the MLP learns, with a small learning rate.
        train(m, target, ft_cfg)
        # 1-tap: let the texture unit blend the latents and run the MLP once (see ntc/filtered.py).
        recs.append(score(m, ref, {**cfg, "name": name}, seconds + time.time() - t0,
                          {**extra, "stage": "ASTC latents, MLP fine-tuned", "finetune_steps": finetune_steps,
                           "filtered_1tap_psnr": filtered.one_tap(m, ref)}, latent_bits=bits)[0])
        for k in range(1, rounds + 1):
            anchors = [g.detach().clone() for g in m.grids]
            unfreeze(m)
            train(m, target, {**cfg, "steps": round_steps, "lr_grid": 0.002, "lr_mlp": 0.002, "finetune_frac": 0.0,
                              "anchor_weight": anchor_weight}, anchors=anchors)
            bits = astc_latents(m, block, workdir)  # train() ended by rounding and freezing the latents
            train(m, target, ft_cfg)
            recs.append(score(m, ref, {**cfg, "name": "%s_r%d" % (name, k)}, seconds + time.time() - t0,
                              {**extra, "stage": "round %d: anchored latents, recompressed, MLP fine-tuned" % k,
                               "anchor_weight": anchor_weight}, latent_bits=bits)[0])
    return recs
