"""P33: the time of codec A's decoder in PyTorch on the GPU of this computer, for the comparison with RTXNTC's own number.

Why: ntc-cli prints "CUDA decompression time" for a whole 2048x2048 chain: 2.9 to 3.0 ms on the RTX 4080 of this
repository and 2.1 ms on a rented RTX 4090 (the logs of scripts/rtxntc_compare.py). Codec A's decoder was timed in
Metal on Apple GPUs only. This script times it on the same NVIDIA GPU as RTXNTC.
It is NOT the same kind of code: RTXNTC's number is from its own CUDA kernels, and this is PyTorch, with one library
call per step and no tuning. On the Mac the same PyTorch code can be compared with the Metal shader of the same file
(scripts/v2_shader_bench.py), which shows how far PyTorch is from a shader. So the result here is an upper limit of
the decode time, not a result of the comparison.

Usage: p33_decode_torch.py FOLDER [FOLDER ...]     folders of ntc/mip_layers_container.py
For each file, in FP32 and in half precision (autocast): the time of all texels of level 0, of the whole chain
(levels 0 to 11), and of the decoder alone on level 0 with the inputs ready. Median of 30 passes after 5 warm-up passes.
One record per file and precision goes to the run record (NTC_RUNS), names p33_decode_<folder>_<precision>.
"""
import os
import sys
import time

import torch

sys.path.insert(0, ".")
from ntc import mip_layers_container  # noqa: E402
from ntc.run import log_run  # noqa: E402

PASSES, WARM = 30, 5


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def median_ms(fn, dev):
    for _ in range(WARM):
        fn()
    sync(dev)
    times = []
    for _ in range(PASSES):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        times.append((time.perf_counter() - t0) * 1000.0)
    return sorted(times)[len(times) // 2]


@torch.no_grad()
def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else dev.type
    for folder in sys.argv[1:]:
        model = mip_layers_container.load(folder).to(dev).eval()
        levels = []
        for k in range(model.n_levels):
            m = model.size >> k
            i = torch.arange(m * m, device=dev)
            levels.append((i % m, i // m, torch.full_like(i, k)))
        texels = sum(x.numel() for x, _, _ in levels)
        assert not model.out_norm
        # one level is one decoder, so the decoder is called directly (decode_feats splits a mixed batch by level)
        mlp_of = lambda k: model.mlp if model.mlp_far is None or k < model.far_from else model.mlp_far  # noqa: E731
        feats0 = model.features(*levels[0])
        for half in (False, True):
            def decode(which, half=half):
                with torch.autocast(dev.type, dtype=torch.float16, enabled=half):
                    for x, y, k in which:
                        mlp_of(int(k[0]))(model.features(x, y, k)).clamp_(0, 1)

            def mlp_only(half=half):
                with torch.autocast(dev.type, dtype=torch.float16, enabled=half):
                    model.mlp(feats0).clamp_(0, 1)

            t0, tc, tm = median_ms(lambda: decode(levels[:1]), dev), median_ms(lambda: decode(levels), dev), median_ms(mlp_only, dev)
            n0 = levels[0][0].numel()
            rec = {"method": "ours", "name": "p33_decode_%s_%s" % (os.path.basename(os.path.normpath(folder)), "half" if half else "float"),
                   "material": model.cfg.get("material"), "resolution": model.size, "device": "PyTorch %s, %s" % (torch.__version__, name),
                   "mip": "all texels of level 0, and of the whole chain; one pass, no file output", "passes": PASSES,
                   "ms_level0": t0, "ms_chain": tc, "ms_level0_decoder_only": tm, "texels_level0": n0, "texels_chain": texels,
                   "ns_per_texel_level0": t0 * 1e6 / n0, "ns_per_texel_chain": tc * 1e6 / texels, "mlp_madds": model.mlp_madds(),
                   "mlp_madds_far": model.mlp_madds(model.mlp_far) if model.mlp_far is not None else model.mlp_madds(),
                   "model_folder": os.path.relpath(folder), "note": "PyTorch, not tuned: an upper limit of the decode time"}
            rec["run_id"] = "-" if os.environ.get("NOLOG") else log_run(rec)
            print("%s %-44s level 0 %7.2f ms (%.2f ns per texel), chain %7.2f ms, decoder alone on level 0 %7.2f ms   [%s]" % (
                rec["run_id"], rec["name"], t0, rec["ns_per_texel_level0"], tc, tm, name), flush=True)


if __name__ == "__main__":
    main()
