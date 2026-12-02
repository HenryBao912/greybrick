"""Turn a target bitrate into a codec config. The rules come from tonight's rate curves.

Codec A (best quality per bit): one latent grid, 2-bit latents (4-bit at high rates), the MLP reads
the 4 neighbouring latent vectors plus a positional encoding. Rate is set by the channel count.
Codec B (hardware-filtered): block-line latents stored as ASTC 4x4 textures at half resolution.
"""
DECODERS = {"quality": [64, 64], "mobile": [16, 16]}
# P11: a second, cheap decoder stored next to the 64,64 one and reading the same latents.
# The weight sets how much the latents listen to the cheap decoder (P11.4 chose it).
TWO = {"aux_hidden": [16, 16], "aux_weight": 0.3}


def two_decoders(cheap=16):
    """Config keys for the second decoder. cheap: its hidden width, 16 (1,088 multiply-adds) or 32 (2,688)."""
    return {"aux_hidden": [cheap, cheap], "aux_weight": TWO["aux_weight"]}
TRAIN = {"batch": 16384, "steps": 32000, "lr_grid": 0.03, "lr_mlp": 0.005, "noise": True}
WEIGHT_BITS = {"fp32": 32, "fp16": 16, "int8": 8}


def mlp_params(in_dim, hidden, out_dim=8):
    total = 0
    for h in hidden:
        total += in_dim * h + h
        in_dim = h
    return total + in_dim * out_dim + out_dim


def codec_a(target_bpp, decoder="quality", weight_mode="fp32", height=2048, width=2048, two=False, cheap=16):
    """Pick grid divisor, bit depth and channel count so the total lands nearest the target.

    two=True: also train and store the cheap 16,16 decoder (one file, two decode costs). Needs decoder="quality".
    """
    hidden = DECODERS[decoder]
    # P2.9: a 1/4 grid wins at the very low end, 4-bit latents win at the high end.
    div, bits = (4, 2) if target_bpp < 1.6 else (2, 2) if target_bpp < 7.0 else (2, 4)
    cells = (height // div) * (width // div)
    # P10.1: update only the latents a batch reads; 2.5x faster at 2048, same quality with the 64,64 decoder.
    # P10.8: with the 16,16 decoder the comparison was inconclusive, so that one keeps plain Adam.
    fast = {"lazy_grid": True, "lr_grid": 0.06} if decoder == "quality" else {}
    best = None
    for ch in range(1, 65):
        total = cells * ch * bits + mlp_params(4 * ch + 12, hidden) * WEIGHT_BITS[weight_mode]
        if two:
            total += mlp_params(4 * ch + 12, [cheap, cheap]) * WEIGHT_BITS[weight_mode]
        bpp = total / float(height * width)
        if best is None or abs(bpp - target_bpp) < abs(best[0] - target_bpp):
            best = (bpp, ch)
    return {"codec": "A", "grids": [{"div": div, "ch": best[1], "bits": bits, "concat": True}], "posenc": True,
            "hidden": hidden, "act": "hardgelu", "weight_mode": weight_mode, **TRAIN, **fast, **(two_decoders(cheap) if two else {})}


def codec_b(target_bpp, decoder="mobile"):
    """One RGBA latent texture at half resolution with ASTC 4x4 costs 2.0 bpp. Use as many as fit."""
    textures = max(1, round(target_bpp / 2.0))
    return {"codec": "B", "grids": [{"div": 2, "ch": 4 * textures, "bits": 8}], "hidden": DECODERS[decoder],
            "act": "hardgelu", "bl_block": 4, "bl_planes": 2, "bl_weight_bits": 2, "weight_mode": "fp32", **TRAIN}


def codec_a_mips(target_bpp, decoder="quality", size=2048, two=False, cheap=16):
    """Codec A with a full mip chain (ntc/mips.py): pick the channel count whose CHAIN lands nearest the target.

    2-bit latents on the first grid, 4-bit on the smaller ones, FP16 weights. target_bpp counts the whole chain.
    """
    hidden = DECODERS[decoder]
    levels = size.bit_length()                                    # 2048 -> 12 levels
    first = (size // 2) ** 2
    rest = sum(max(1, size >> (2 * j + 1)) ** 2 for j in range(1, (levels + 1) // 2))
    best = None
    for ch in range(1, 65):
        total = first * ch * 2 + rest * ch * 4 + mlp_params(4 * ch + 12 + levels, hidden) * 16
        if two:
            total += mlp_params(4 * ch + 12 + levels, [cheap, cheap]) * 16
        bpp = total / float(size * size)
        if best is None or abs(bpp - target_bpp) < abs(best[0] - target_bpp):
            best = (bpp, ch)
    return {"ch": best[1], "bits": 2, "low_bits": 4, "hidden": hidden, "act": "hardgelu", "weight_mode": "fp16",
            "batch": 16384, "steps": 96000, "lr_grid": 0.06, "lr_mlp": 0.005, "mip_decay": 4.0, **(two_decoders(cheap) if two else {})}
