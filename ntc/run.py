"""Run one config end to end and append one line to results/runs.jsonl.

Every number in the docs must be traceable to a line in that file.
"""
import json
import os
import time

import numpy as np
import torch

from ntc import filtered, metrics, quant
from ntc.data import load_material, material_tag
from ntc.model import Codec
from ntc.train import train

try:
    import fcntl
except ImportError:  # Windows has no fcntl; msvcrt locks the file there
    fcntl = None
    import msvcrt

# NTC_RUNS and NTC_RUN_PREFIX: a second machine writes its records to its own file with its own ids, so that two
# machines never add lines to the same file at the same time.
RUNS = os.environ.get("NTC_RUNS", "results/runs.jsonl")
PREFIX = os.environ.get("NTC_RUN_PREFIX", "r")
DEFAULTS = {
    "material": "textures/hutong_wall/material.json", "size": 1024,
    "posenc": False, "act": "relu", "normal_xy": False, "noise": False, "finetune_frac": 0.0,
    "steps": 4000, "batch": 65536, "lr_grid": 0.01, "lr_mlp": 0.005, "schedule": "cosine",
    "map_weights": None, "seed": 0, "weight_mode": "fp32",
}
_cache = {}


def device():
    """MPS on a Mac, CUDA where there is an NVIDIA GPU, the CPU otherwise. Every run of 13 to 15 Nov 2026 was on MPS."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_material(manifest, size):
    """Reference as uint8 (H, W, 8). Cached so a sweep loads the PNGs once."""
    key = (manifest, size)
    if key not in _cache:
        _cache[key] = load_material(manifest, size)[0]
    return _cache[key]


def log_run(record):
    """Append one result line. Returns the run id (the line number in the file)."""
    os.makedirs("results", exist_ok=True)
    with open(RUNS, "a+", newline="\n") as f:  # newline: the same line ends on Windows as on the Mac
        # Two jobs may log at once; the lock keeps ids unique.
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        else:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # waits for the first byte; released when the file closes
        f.seek(0)
        run_id = "%s%04d" % (PREFIX, sum(1 for _ in f) + 1)
        record = {"run_id": run_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        f.write(json.dumps(record) + "\n")
    return run_id


def summary_line(rec):
    return "%s %-28s %-14s %4d  bpp %6.3f  all %6.2f  col %6.2f  nrm %6.2f  rgh %6.2f  ao %6.2f  ang %5.2f  %5.0fs" % (
        rec.get("run_id", ""), rec["name"], rec["material"], rec["resolution"], rec["bpp"], rec["psnr_all"],
        rec["psnr_color"], rec["psnr_normal"], rec["psnr_roughness"], rec["psnr_ao"], rec["normal_angle_deg"],
        rec.get("seconds", 0))


def build_and_train(cfg):
    """Returns (trained model with quantized latents, reference uint8, training seconds)."""
    cfg = {**DEFAULTS, **cfg}
    ref = get_material(cfg["material"], cfg["size"])
    h, w, _ = ref.shape
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = device()
    if cfg.get("bl_block"):
        from ntc.blockline import BlockLineCodec  # codec B's ASTC-aware latents
        model = BlockLineCodec(cfg, h, w).to(dev)
    elif cfg.get("aux_hidden"):
        from ntc.two_decoders import TwoDecoderCodec  # P11.3: a second, cheap decoder on the same latents
        model = TwoDecoderCodec(cfg, h, w).to(dev)
    else:
        model = Codec(cfg, h, w).to(dev)
    target = torch.from_numpy(ref.reshape(-1, 8)).to(dev).float() / 255.0
    curve_path = cfg.get("curve_path")
    seconds = train(model, target, cfg, curve_path)
    return model, ref, seconds, cfg


def score(model, ref, cfg, seconds, extra=None, latent_bits=None):
    """Decode the whole image from the shipped state, measure, and log.

    latent_bits: pass the real stored size when the latents are not raw (codec B stores them as ASTC).
    """
    h, w, _ = ref.shape
    quant.quantize_mlp_(model.mlp, cfg["weight_mode"])  # decode with the weights as they are stored
    out = model.decode_image()
    latent_bits = model.latent_bits() if latent_bits is None else latent_bits
    mlp_bits = quant.mlp_bits(model.mlp, cfg["weight_mode"])  # FP32 unless Phase 4 quantized the weights
    total_bits = latent_bits + mlp_bits
    rec = {
        "method": "ours", "codec": cfg.get("codec", "A"), "name": cfg["name"],
        "material": material_tag(cfg["material"]), "resolution": h, "mip": "0 only",
        "device": str(model.grids[0].device), "seed": cfg["seed"],
        "bits": total_bits, "bytes": total_bits / 8, "bpp": metrics.bpp(total_bits, h, w),
        "latent_bits": latent_bits, "mlp_bits": mlp_bits, "mlp_params": model.mlp_params(),
        "mlp_madds": model.mlp_madds(), "seconds": round(seconds, 1),
        **metrics.evaluate(ref, out), "filtered_4tap_psnr": filtered.four_tap(ref, out), "config": cfg,
    }
    if cfg.get("save_decoded"):  # keep the decoded maps for the crop figures
        np.save(cfg["save_decoded"], out)
    rec.update(extra or {})
    rec["run_id"] = log_run(rec)
    print(summary_line(rec), flush=True)
    return rec, out


def run_one(cfg):
    model, ref, seconds, cfg = build_and_train(cfg)
    rec, _ = score(model, ref, cfg, seconds)
    return rec


def run_configs(cfgs):
    return [run_one(c) for c in cfgs]
