"""Train and score codec A with a full mip chain, and the ASTC baseline with a full mip chain (P10.3).

Both sides are scored against the same reference mips (ntc.mips.build_mips) with the same
evaluate(). "bpp" in these records = all stored bits of the whole chain / texels of mip 0,
so it can be compared with the mip-0-only tables: it is what the material costs in memory.
"""
import math
import time

import torch

from ntc import metrics, mip_container, quant
from ntc.astc import astc_material
from ntc.data import material_tag
from ntc.lazy_adam import LazyRowAdam
from ntc.mip_layers import LayeredMipCodec
from ntc.mips import MipCodec, build_mips
from ntc.run import DEFAULTS, device, get_material, log_run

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


def train_mips(model, mips, cfg):
    dev = model.table.device
    target = torch.cat([torch.from_numpy(m.reshape(-1, 8)) for m in mips]).to(dev).float() / 255.0
    toff = torch.tensor([0] + [m.shape[0] * m.shape[1] for m in mips[:-1]]).cumsum(0).to(dev)
    k = level_batch(model, cfg["batch"], cfg.get("mip_decay", 2.0), cfg.get("mip_head")).to(dev)
    m_size, t_off = model.msize[k], toff[k]
    # Loss weight per query. level_weights (P11.9): {"big": [level 0, other levels], "aux": [...]}, to train each
    # decoder mostly for the levels it will be used on. Default: 1 for the big decoder, aux_weight for the cheap one.
    lw = cfg.get("level_weights") or {"big": [1.0, 1.0], "aux": [cfg.get("aux_weight", 1.0)] * 2}
    w_big, w_aux = [torch.where(k == 0, lw[name][0], lw[name][1]).float() for name in ("big", "aux")]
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
    t0 = time.time()
    model.train()
    for step in range(steps):
        scale = 0.5 * (1.0 + math.cos(math.pi * step / steps))
        if step == freeze_step:
            model.freeze()
        if step == ste_step:
            model.ste = True
        opt.param_groups[0]["lr"] = cfg["lr_mlp"] * scale
        # A random texel inside each query's own level.
        x = torch.minimum((torch.rand(k.shape[0], device=dev) * m_size).long(), m_size - 1)
        y = torch.minimum((torch.rand(k.shape[0], device=dev) * m_size).long(), m_size - 1)
        feats, goal = model.features(x, y, k), target[t_off + y * m_size + x]
        loss = (w_big * ((decode(feats) - goal) ** 2).mean(1)).mean()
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
    if cfg.get("layers") and cfg.get("save_folder"):
        raise ValueError("a codec with cfg['layers'] (P19) has no file format yet: run it without save_folder")
    model = (LayeredMipCodec if cfg.get("layers") else MipCodec)(cfg, h).to(device())   # layers: ntc/mip_layers.py
    if cfg.get("out_norm"):
        model.set_range(mips)
    seconds = train_mips(model, mips, cfg)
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
        file_bits = mip_container.save(model, cfg["save_folder"], cfg["weight_mode"])
        seconds = time.time() - t_start
        model = mip_container.load(cfg["save_folder"], device=str(model.table.device))
        extra = {"measured_from": "files in " + cfg["save_folder"], "computed_bits": bits}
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
