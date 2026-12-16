"""Train and score codec A with a full mip chain, and the ASTC baseline with a full mip chain (P10.3).

Both sides are scored against the same reference mips (ntc.mips.build_mips) with the same
evaluate(). "bpp" in these records = all stored bits of the whole chain / texels of mip 0,
so it can be compared with the mip-0-only tables: it is what the material costs in memory.
"""
import math
import time

import torch

from ntc import metrics, mip_container, mip_layers_container, q8, quant
from ntc.astc import astc_material
from ntc.data import material_tag
from ntc.lazy_adam import FastRowAdam, LazyRowAdam
from ntc.mip_layers import LayeredMipCodec
from ntc.mips import MipCodec, build_mips
from ntc.run import DEFAULTS, device, get_material, log_run
from ntc.train import channel_weights

REPORT_LEVELS = 6  # levels 0..5 go into the tables (2048 down to 64); smaller ones have too few texels for PSNR


def level_batch(model, batch, decay, head=None):
    """How many queries each level gets per step, as one fixed tensor of level numbers.

    Share of level k is proportional to decay^-k. decay 4 = every texel of the chain equally
    often (mip 0 gets 75%). decay 2 gives the small levels more passes per texel.
    head (P19), for example [0.6, 0.15]: the shares of the first levels, given directly. The other levels divide
    what is left among them by decay^-k.
    """
    share = torch.tensor([decay ** -k for k in range(model.n_levels)])
    if head:
        rest = share[len(head):]
        share = torch.cat([torch.tensor(head), rest / rest.sum() * (1.0 - sum(head))])
    counts = torch.clamp(torch.round(batch * share / share.sum()), min=1).long()
    return torch.repeat_interleave(torch.arange(model.n_levels), counts)


def train_mips_fast(model, mips, cfg):
    """train_mips with less overhead per step (P23). The training is the same: the same samples per step, the same loss,
    the same two Adam rules, the same schedule. Results differ from train_mips only as two runs of train_mips differ
    (rounding, and the order of the sums on the GPU). Three keys, all off by default, each needs the one before it:

      cfg["fast"]        the per-level constants are computed one time, the two decoders read two slices of the batch
                         (the batch is sorted by level), so a step has no GPU-to-CPU sync (LayeredMipCodec.fast_*)
      cfg["fast_adam"]   FastRowAdam for the latents and the fused Adam of PyTorch for the decoders (CUDA)
      cfg["fast_graph"]  CUDA only: after 3 normal steps the whole step is recorded as one CUDA graph and replayed, so
                         a step is one call from Python. The learning rates are then tensors, written before each step.

    Only for LayeredMipCodec (cfg["layers"]) without the second, cheap decoder.
    """
    if not hasattr(model, "fast_setup") or model.aux is not None:
        raise ValueError('cfg["fast"] needs cfg["layers"] and no cheap decoder')
    if cfg.get("map_weights"):
        raise ValueError('cfg["map_weights"] (P41) is in the plain loop only')
    if not cfg.get("fast") or (cfg.get("fast_graph") and not cfg.get("fast_adam")):
        raise ValueError('cfg["fast_adam"] needs cfg["fast"], and cfg["fast_graph"] needs cfg["fast_adam"]')
    dev = model.table.device
    cuda = dev.type == "cuda"
    target = torch.cat([torch.from_numpy(m.reshape(-1, 8)) for m in mips]).to(dev).float() / 255.0
    toff = torch.tensor([0] + [m.shape[0] * m.shape[1] for m in mips[:-1]]).cumsum(0).to(dev)
    k = level_batch(model, cfg["batch"], cfg.get("mip_decay", 2.0), cfg.get("mip_head")).to(dev)
    m_size, t_off = model.msize[k], toff[k]
    m_max = m_size - 1
    lw = cfg.get("level_weights") or {"big": [1.0, 1.0]}
    w_big = torch.where(k == 0, lw["big"][0], lw["big"][1]).float()
    even = bool((w_big == 1.0).all())                              # every query weighs 1: the loss is the plain mean
    model.fast_setup(k)
    params = list(model.mlp.parameters()) + (list(model.mlp_far.parameters()) if model.mlp_far is not None else [])
    graph = bool(cfg.get("fast_graph")) and cuda
    # In a CUDA graph a learning rate that is a Python number would be recorded as a constant. A tensor is read at each replay.
    lr_mlp = torch.tensor(cfg["lr_mlp"], device=dev) if graph else cfg["lr_mlp"]
    lr_grid = torch.tensor(cfg["lr_grid"], device=dev) if graph else cfg["lr_grid"]
    if cfg.get("fast_adam"):
        lazy = FastRowAdam(model.grids)
        opt = torch.optim.Adam(params, lr=lr_mlp, **({"fused": True, "capturable": graph} if cuda else {}))
    else:
        lazy, opt = LazyRowAdam(model.grids), torch.optim.Adam(params, lr=lr_mlp)
    steps = cfg["steps"]
    freeze_step = int(steps * cfg["freeze_at"]) if cfg.get("freeze_at") else -1
    ste_step = int(steps * cfg["ste_from"]) if cfg.get("ste_from") else -1
    q8_step = int(steps * cfg["q8"]["from"]) if cfg.get("q8") else -1   # P36c: the 8-bit decoders of P36b, as in train_mips

    def one_step(lr_grid_now):
        # The random numbers are drawn in the order of train_mips: x, y, then the noise of each layer.
        x = torch.minimum((torch.rand(k.shape[0], device=dev) * m_size).long(), m_max)
        y = torch.minimum((torch.rand(k.shape[0], device=dev) * m_size).long(), m_max)
        feats, goal = model.fast_features(torch.stack([x, y])), target[t_off + y * m_size + x]
        out = model.fast_decode(feats)
        loss = torch.nn.functional.mse_loss(out, goal) if even else (w_big * ((out - goal) ** 2).mean(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lazy.step(model.touched, lr_grid_now)
        model.touched = []

    t0 = time.time()
    model.train()
    recorded, normal_steps = None, 3
    for step in range(steps):
        scale = 0.5 * (1.0 + math.cos(math.pi * step / steps))
        if step == freeze_step:
            model.freeze()
            recorded = None                                         # the step is another one from here: record it again
        if step == ste_step:
            model.ste = True
            recorded = None
        if step == q8_step:
            model.q8 = q8.calibrate(model)                          # the cuts of the hidden layers, measured one time
            recorded = None
        if not graph:
            opt.param_groups[0]["lr"] = cfg["lr_mlp"] * scale
            one_step(cfg["lr_grid"] * scale)
            continue
        lr_mlp.fill_(cfg["lr_mlp"] * scale)
        lr_grid.fill_(cfg["lr_grid"] * scale)
        if normal_steps:                                            # the optimizers make their state in the first steps
            normal_steps -= 1
            one_step(lr_grid)
            continue
        if recorded is None:
            recorded = torch.cuda.CUDAGraph()
            with torch.cuda.graph(recorded):                        # recording runs nothing; the replay below is the step
                one_step(lr_grid)
        recorded.replay()
    model.freeze()
    if cuda:
        torch.cuda.synchronize()
    return time.time() - t0


def train_mips(model, mips, cfg):
    if cfg.get("fast") or cfg.get("fast_adam") or cfg.get("fast_graph"):   # P23. Off by default: the code below is the frozen v2.
        return train_mips_fast(model, mips, cfg)
    dev = model.table.device
    target = torch.cat([torch.from_numpy(m.reshape(-1, 8)) for m in mips]).to(dev).float() / 255.0
    toff = torch.tensor([0] + [m.shape[0] * m.shape[1] for m in mips[:-1]]).cumsum(0).to(dev)
    k = level_batch(model, cfg["batch"], cfg.get("mip_decay", 2.0), cfg.get("mip_head")).to(dev)
    m_size, t_off = model.msize[k], toff[k]
    # Loss weight per query. level_weights (P11.9): {"big": [level 0, other levels], "aux": [...]}, to train each
    # decoder mostly for the levels it will be used on. Default: 1 for the big decoder, aux_weight for the cheap one.
    lw = cfg.get("level_weights") or {"big": [1.0, 1.0], "aux": [cfg.get("aux_weight", 1.0)] * 2}
    w_big, w_aux = [torch.where(k == 0, lw[name][0], lw[name][1]).float() for name in ("big", "aux")]
    # P41. map_weights: {"color": 1, "normal": 2, ...}, the loss weight of each map. Default None: every channel weighs 1.
    w_map = channel_weights(cfg, 8, dev) if cfg.get("map_weights") else None
    lazy = LazyRowAdam(model.grids)
    aux = list(model.aux.parameters()) if model.aux is not None else []
    far = list(model.mlp_far.parameters()) if getattr(model, "mlp_far", None) is not None else []   # P19: the decoder of the small levels
    opt = torch.optim.Adam(list(model.mlp.parameters()) + aux + far, lr=cfg["lr_mlp"])
    steps = cfg["steps"]
    decode = getattr(model, "decode_feats", model.mlp)   # ntc/mip_layers.py may map the output to each channel's range
    # P19. freeze_at 0.9: at 90% of the steps the latents are rounded and fixed, and only the decoder trains on, on the
    # exact stored values and without noise (RTXNTC does this at 95%). ste_from 0.5: from 50% the decoder sees the
    # rounded latents and the latents still train (straight-through), in place of the noise.
    freeze_step = int(steps * cfg["freeze_at"]) if cfg.get("freeze_at") else -1
    ste_step = int(steps * cfg["ste_from"]) if cfg.get("ste_from") else -1
    q8_step = int(steps * cfg["q8"]["from"]) if cfg.get("q8") else -1   # P36b: from here the decoders run in 8-bit integers
    t0 = time.time()
    model.train()
    for step in range(steps):
        scale = 0.5 * (1.0 + math.cos(math.pi * step / steps))
        if step == freeze_step:
            model.freeze()
        if step == ste_step:
            model.ste = True
        if step == q8_step:
            model.q8 = q8.calibrate(model)
        opt.param_groups[0]["lr"] = cfg["lr_mlp"] * scale
        # A random texel inside each query's own level.
        x = torch.minimum((torch.rand(k.shape[0], device=dev) * m_size).long(), m_size - 1)
        y = torch.minimum((torch.rand(k.shape[0], device=dev) * m_size).long(), m_size - 1)
        feats, goal = model.features(x, y, k), target[t_off + y * m_size + x]
        err = (decode(feats) - goal) ** 2
        loss = (w_big * (err if w_map is None else err * w_map).mean(1)).mean()
        if aux:
            # P11: the cheap decoder learns from the same latents. Its weight only sets how much the latents listen to it.
            loss = loss + (w_aux * ((model.aux(feats) - goal) ** 2).mean(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lazy.step(model.touched, cfg["lr_grid"] * scale)
        model.touched = []
    model.freeze()
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


def level_rows(mips, decoded):
    """Per-level metrics for the levels that go into the tables."""
    return [{"level": k, "size": mips[k].shape[0], **metrics.evaluate(mips[k], decoded[k])}
            for k in range(min(REPORT_LEVELS, len(mips)))]


def chain_line(rec):
    per = "  ".join("%.2f" % r["psnr_all"] for r in rec["mips"])
    return "%s %-30s %-14s %4d  chain bpp %6.3f  PSNR by level: %s  %5.0fs" % (
        rec["run_id"], rec["name"], rec["material"], rec["resolution"], rec["bpp"], per, rec["seconds"])


def run_mip(cfg):
    cfg = {**DEFAULTS, **cfg}
    ref = get_material(cfg["material"], cfg["size"])
    h, w, _ = ref.shape
    mips = build_mips(ref)
    t_start = time.time()
    torch.manual_seed(cfg["seed"])
    files = mip_layers_container if cfg.get("layers") else mip_container   # the file format of the codec class
    model = (LayeredMipCodec if cfg.get("layers") else MipCodec)(cfg, h).to(device())   # layers: ntc/mip_layers.py
    if cfg.get("out_norm"):
        model.set_range(mips)
    if cfg.get("init_from"):                             # P36b: start from a trained file; its latents stay as they are
        model.load_state_dict(files.load(cfg["init_from"], device=str(model.table.device)).state_dict())
        model.freeze()
    # cfg["tf32"] (P27, P29): on a CUDA GPU the matrix products of the TRAINING run with TF32 arithmetic (10-bit mantissas
    # inside the GPU), which is faster. The decoding for the score below runs without it, as for every other file.
    tf32 = bool(cfg.get("tf32")) and torch.cuda.is_available()
    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    try:
        seconds = train_mips(model, mips, cfg)
    finally:
        if tf32:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before
    if cfg.get("q8"):
        # P36b: the stored decoder is the 8-bit one. The weights become the values of the stored integers; the count is
        # 8 bits per weight (ntc/q8.py). The container below keeps them as 32-bit floats, which hold those values exactly.
        if model.q8 is None:                             # no training step ran after the switch (steps = 0)
            model.q8 = q8.calibrate(model)
        cfg["q8"] = {**cfg["q8"], "hmax": model.q8}      # goes into the header: a loaded file decodes with the scheme
        cfg["weight_mode"] = "fp32"
        q8.harden_(model.mlp, model.q8[0], model.q8_whole)
        mlp_bits = q8.bits(model.mlp)
        if getattr(model, "mlp_far", None) is not None:
            q8.harden_(model.mlp_far, model.q8[1], model.q8_whole)
            mlp_bits += q8.bits(model.mlp_far)
    else:
        quant.quantize_mlp_(model.mlp, cfg["weight_mode"])
        mlp_bits = quant.mlp_bits(model.mlp, cfg["weight_mode"])
        if getattr(model, "mlp_far", None) is not None:      # P19: the file holds the second decoder too
            quant.quantize_mlp_(model.mlp_far, cfg["weight_mode"])
            mlp_bits += quant.mlp_bits(model.mlp_far, cfg["weight_mode"])
    aux_bits = 0
    if model.aux is not None:
        quant.quantize_mlp_(model.aux, cfg["weight_mode"])
        aux_bits = quant.mlp_bits(model.aux, cfg["weight_mode"])  # the file holds both MLPs
    bits = model.latent_bits() + mlp_bits + aux_bits + (model.extra_bits() if hasattr(model, "extra_bits") else 0)
    extra = {}
    if cfg.get("save_folder"):
        # Command-line path: write the files, then decode from the files alone and count their real size.
        file_bits = files.save(model, cfg["save_folder"], cfg["weight_mode"])
        seconds = time.time() - t_start
        model = files.load(cfg["save_folder"], device=str(model.table.device))
        extra = {"measured_from": "files in " + cfg["save_folder"], "computed_bits": bits}
        if cfg.get("q8"):                                # the container holds the 8-bit weights as 32-bit floats
            extra = {"measured_from": "files in " + cfg["save_folder"] + "; the size is counted with 8-bit weights (ntc/q8.py)",
                     "container_bits": file_bits}
        else:
            bits = file_bits
    decoded = [model.decode_level(k) for k in range(len(mips))]
    rows = level_rows(mips, decoded)
    if model.aux is not None:
        model.use_aux = True  # the same file, decoded with the cheap decoder
        extra.update({"aux_bits": aux_bits, "aux_madds": model.mlp_madds(model.aux),
                      "mips_small": level_rows(mips, [model.decode_level(k) for k in range(REPORT_LEVELS)])})
        model.use_aux = False
    rec = {
        "method": "ours", "codec": "A-mip", "name": cfg["name"], "material": material_tag(cfg["material"]),
        "resolution": h, "mip": "full chain; top-level metrics are level 0", "device": str(model.table.device),
        "seed": cfg["seed"], "bits": bits, "bytes": bits / 8, "bpp": metrics.bpp(bits, h, w),
        "latent_bits": model.latent_bits(), "mlp_bits": mlp_bits, "mlp_params": model.mlp_params(),
        "mlp_madds": model.mlp_madds(), "seconds": round(seconds, 1),
        **{key: val for key, val in rows[0].items() if key not in ("level", "size")}, "mips": rows, "config": cfg, **extra,
    }
    if getattr(model, "mlp_far", None) is not None:      # P24: "mlp_madds" is the decoder of levels 0 and 1, this one the other
        rec["mlp_madds_far"] = model.mlp_madds(model.mlp_far)
    rec["run_id"] = log_run(rec)
    print(chain_line(rec), flush=True)
    if model.aux is not None:
        print("%s   same file, small decoder:%s PSNR by level: %s" % (
            rec["run_id"], " " * 39, "  ".join("%.2f" % r["psnr_all"] for r in rec["mips_small"])), flush=True)
    return rec


def run_astc_chain(manifest, size, blocks, name):
    """ASTC with the same block sizes on every level, the way an engine ships a mipped texture."""
    ref = get_material(manifest, size)
    h, w, _ = ref.shape
    mips = build_mips(ref)
    t0 = time.time()
    decoded, bits = [], 0
    for k, m in enumerate(mips):
        out, level_bits, _ = astc_material(m, blocks, "runs_cache/astc_chain_%s_%d/level%d" % (material_tag(manifest), h, k))
        decoded.append(out)
        bits += level_bits
    rows = level_rows(mips, decoded)
    rec = {
        "method": "astc", "name": name, "material": material_tag(manifest), "resolution": h,
        "mip": "full chain; top-level metrics are level 0", "device": "cpu (astcenc -thorough)", "seed": None,
        "bits": bits, "bytes": bits / 8, "bpp": metrics.bpp(bits, h, w), "seconds": round(time.time() - t0, 1),
        **{key: val for key, val in rows[0].items() if key not in ("level", "size")}, "mips": rows,
        "config": {"blocks": blocks, "material": manifest, "size": size},
    }
    rec["run_id"] = log_run(rec)
    print(chain_line(rec), flush=True)
    return rec
