"""Training loop. Compressing a material = overfitting one small model to it."""
import json
import math
import time

import torch

from ntc.lazy_adam import LazyRowAdam
from ntc.model import sample_grid
from ntc.slim import decode_slim, zero_upper_

# Channels the MLP predicts when the normal is stored as XY only (z is rebuilt after decoding).
CHANNELS_XY = [0, 1, 2, 3, 4, 6, 7]


def channel_weights(cfg, out_ch, device):
    """Per-channel loss weights from per-map weights. Mean is 1 so the loss scale stays the same."""
    w = cfg.get("map_weights") or {"color": 1.0, "normal": 1.0, "roughness": 1.0, "ao": 1.0}
    n_normal = 2 if out_ch == 7 else 3
    per = [w["color"]] * 3 + [w["normal"]] * n_normal + [w["roughness"], w["ao"]]
    t = torch.tensor(per, dtype=torch.float32, device=device)
    return t / t.mean()


def train(model, target, cfg, curve_path=None, anchors=None):
    """target: float tensor (H*W, 8) in [0, 1] on the training device. Returns seconds spent.

    anchors: optional list of tensors shaped like the grids. Used by codec B's second round to
    keep the latents near values ASTC has already shown it can store.
    """
    dev = target.device
    steps, batch = cfg["steps"], cfg["batch"]
    if model.out_ch == 7:
        target = target[:, CHANNELS_XY]
    weights = channel_weights(cfg, model.out_ch, dev)

    # Two learning rates: latents are free values and can move fast, MLP weights are shared
    # by every texel and need a gentler step.
    lazy = LazyRowAdam(model.grids) if cfg.get("lazy_grid") else None  # P10.1: update only the rows that were read
    groups = [] if lazy else [{"params": model.latent_params(), "lr": cfg["lr_grid"]}]
    aux = list(model.aux.parameters()) if hasattr(model, "aux") else []  # second decoder of ntc/two_decoders.py
    opt = torch.optim.Adam(groups + [{"params": list(model.mlp.parameters()) + aux, "lr": cfg["lr_mlp"]}])
    base_lrs = ([] if lazy else [cfg["lr_grid"]]) + [cfg["lr_mlp"]]
    scale, extra = 1.0, 0.0
    # Last part of training: latents are rounded and fixed, only the MLP keeps learning,
    # so it adapts to the exact values that will be stored.
    freeze_at = steps - int(steps * cfg.get("finetune_frac", 0.0))
    n = target.shape[0]
    width = model.width
    curve = []
    t0 = time.time()
    model.train()
    for step in range(steps):
        if step == freeze_at and not model.frozen:
            model.freeze()
        if cfg.get("schedule", "cosine") == "cosine":
            scale = 0.5 * (1.0 + math.cos(math.pi * step / steps))  # 1 at the start, 0 at the end
            for group, lr in zip(opt.param_groups, base_lrs):
                group["lr"] = lr * scale
        idx = torch.randint(0, n, (batch,), device=dev)  # random texels
        if cfg.get("train_filtered"):
            # Codec B option: query BETWEEN texels and ask for the bilinear-filtered reference there,
            # so that "filter the latents, then decode" learns to match "decode, then filter".
            xf = (idx % width).float() + torch.rand(batch, device=dev) - 0.5
            yf = (idx // width).float() + torch.rand(batch, device=dev) - 0.5
            pred = model(xf, yf)
            goal = sample_grid(target.view(n // width, width, -1), xf, yf, concat=False)
        elif cfg.get("filter_loss"):
            # P10.2: the batch is made of 2x2 texel blocks. Besides the error of each texel we also
            # punish the error of the block AVERAGE, which is what a half-way bilinear sample shows.
            x0 = torch.randint(0, width - 1, (batch // 4,), device=dev)
            y0 = torch.randint(0, n // width - 1, (batch // 4,), device=dev)
            xs, ys = torch.cat([x0, x0 + 1, x0, x0 + 1]), torch.cat([y0, y0, y0 + 1, y0 + 1])
            pred, goal = model(xs, ys), target[ys * width + xs]
            block_err = (pred - goal).view(4, batch // 4, -1).mean(0)
            extra = cfg["filter_loss"] * ((block_err ** 2) * weights).mean()
        else:
            feats = model.features(idx % width, idx // width)
            pred, goal, extra = model.mlp(feats), target[idx], 0.0
            if cfg.get("aux_hidden"):
                # P11.3: a separate small MLP on the same latents. aux_detach: its error does not reach
                # the latents, so they are trained for the big decoder only.
                src = feats.detach() if cfg.get("aux_detach") else feats
                extra = cfg.get("aux_weight", 1.0) * (((model.aux(src) - goal) ** 2) * weights).mean()
            for w in cfg.get("slim", []):
                # P11 nested decoder: the same latents must also decode through the first w units of each layer.
                extra = extra + cfg.get("slim_weight", 1.0) * (((decode_slim(model.mlp, feats, w) - goal) ** 2) * weights).mean()
        loss = (((pred - goal) ** 2) * weights).mean() + extra
        if anchors is not None:
            loss = loss + cfg["anchor_weight"] * sum(((g - a) ** 2).mean() for g, a in zip(model.grids, anchors))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if cfg.get("slim_tri"):
            zero_upper_(model.mlp, cfg["slim"][0])  # P11.2 progressive layout: keep the small decoder self-contained
        if lazy:
            lazy.step(model.touched, cfg["lr_grid"] * scale)
            model.touched = []
        elif not model.frozen:
            model.clamp_latents()  # stored values cannot leave [0, 1]
        if curve_path and (step % 100 == 0 or step == steps - 1):
            curve.append({"step": step, "train_psnr": -10.0 * math.log10(loss.item()), "seconds": time.time() - t0})
    if not model.frozen:
        model.freeze()  # the shipped latents are always the rounded ones
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - t0
    if curve_path:
        with open(curve_path, "w") as f:
            json.dump(curve, f)
    return seconds
