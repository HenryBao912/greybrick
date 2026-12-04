"""P19: other latent grid layouts at the headline memory, on easy and on hard materials.

Usage: p19_grid_layouts.py LAYOUT[,LAYOUT...] MATERIAL...     MATERIAL: hutong2k, standin2k, or an ambientCG id in lower case (tiles101)
       p19_grid_layouts.py list                               the layouts and their bits per pixel at 2048
Env: SEED (default 0), STEPS (default 96000). Other values add _seed<N> and _s<N>k to the name.
     HIDDEN (default 64,64): the decoder's hidden layers, for example 64,48,32. Adds _h64-48-32 to the name.
     BATCH (default 16384): texels per step. Adds _b<N>k to the name.
     DECAY (default 2): the share of mip level k in a step is DECAY^-k. 4 = every texel equally often. Adds _d<N>.
     CENTER=1: the decoder reads the latents as -1..1. Adds _ctr.  OUTNORM=1: output per channel range. Adds _on.
     FREEZE (for example 0.9): round and fix the latents at this part of the steps, the decoder trains on. Adds _fz0.9.
     LRGRID (default 0.06): learning rate of the latents. Adds _lg<N>.  RTXINIT=1: RTXNTC's start values for the latents
     (normal around 0.5) and for the weights (normal, sqrt(2 / inputs)). Adds _ri.
     FAR (for example 2): mip levels from this one on have their own decoder. Adds _far2.
     HEAD (for example 0.6,0.15): the shares of the first levels in a step, given directly. Adds _hd0.6-0.15.
     SAVE=1: write the files to out/<name>/ and score the decode of those files (ntc/mip_layers_container.py).
     STE (for example 0.5): from this part of the steps the decoder sees the rounded latents (straight-through). Adds _ste0.5.

Why. The layout of the headline codec (one grid at half resolution, 8 channels, 2 bits) was chosen on the hutong wall
only (P2.2, P2.8, P5.1), and that wall is a hard material. The 30-material benchmark shows that codec A loses to RTXNTC
on the easy materials, on color, roughness and AO more than on the normal. RTXNTC stores fewer numbers with more bits
on coarser grids. This experiment asks if such a layout, or a mix of the two, is better on the materials where codec A
loses, and what it costs on the materials where codec A wins.

Every layout has the same chain memory as the headline (4.57 bpp at 2048, within 0.01), the same 64,64 decoder and the
same training. Only the grids change (ntc/mip_layers.py). A layer is written L(shift, channels, bits/bits of the
later pairs): shift 1 is half the resolution of the even level, shift 2 a quarter, shift 3 an eighth. "blend" layers
give the decoder the bilinear blend of 4 cells; the other layers give it the 4 cells side by side.

Records go to results/runs.jsonl, names p19_<material>_<layout>. A name that is in the file is not run again.
Without SAVE=1 the memory is computed from the grids and the FP16 weights. With SAVE=1 it is the size of the files.
"""
import json
import os
import sys

from best import HUTONG_2K, QUALITY, STANDIN_2K

sys.path.insert(0, ".")
from ntc.mip_layers import LayeredMipCodec  # noqa: E402
from ntc.mip_run import run_mip  # noqa: E402
from ntc.run import RUNS  # noqa: E402


def L(shift, ch, bits, low_bits, blend=False):
    return {"shift": shift, "ch": ch, "bits": bits, "low_bits": low_bits, "blend": blend}


LAYOUTS = {
    "base":   [L(1, 8, 2, 4)],                                  # the headline layout, through the new class (a check)
    "h4b4":   [L(1, 4, 4, 8)],                                  # half resolution, half the channels, twice the bits
    "q16":    [L(2, 16, 4, 8, blend=True)],                     # quarter resolution, 16 channels of 4 bits, blended
    "q16c":   [L(2, 16, 4, 8)],                                 # the same, 4 cells side by side
    "mix44":  [L(1, 4, 2, 6), L(2, 8, 4, 4, blend=True)],       # 2 bpp fine and coarse-valued + 2 bpp coarse and fine-valued
    "mix62":  [L(1, 6, 2, 4), L(2, 4, 4, 8, blend=True)],       # 3 bpp + 1 bpp
    "ntc":    [L(2, 13, 4, 8, blend=True), L(3, 12, 4, 8, blend=True)],   # two blended coarse grids, as RTXNTC describes its own
    # RTXNTC's own shape at its 3.75 rate (4.03 chain bpp, not the headline memory): 12 features at 1/4 and 12 at 1/8, 4 bits.
    "ntc12":  [L(2, 12, 4, 4, blend=True), L(3, 12, 4, 4, blend=True)],
    "ntc14":  [L(2, 14, 4, 4, blend=True), L(3, 12, 4, 4, blend=True)],   # the same kind of shape at the headline memory
    # Not a codec, a diagnosis: mix44 with 16-bit latents (about 20 bpp). It shows what the 2-bit and 4-bit rounding costs.
    "mix44_16bit": [L(1, 4, 16, 16), L(2, 8, 16, 16, blend=True)],
}


def material(key):
    if key in ("hutong2k", "standin2k"):
        return {"hutong2k": HUTONG_2K, "standin2k": STANDIN_2K}[key]
    return {"material": "textures/acg_%s/material.json" % key, "size": None}


def main():
    if sys.argv[1:] == ["list"]:
        for name, layers in LAYOUTS.items():
            m = LayeredMipCodec({"layers": layers, **QUALITY}, 2048)
            bits = m.latent_bits() + 16 * m.mlp_params()
            print("%-6s %.3f bpp  %5d multiply-adds  %2d decoder inputs from latents  %s" % (
                name, bits / 2048 ** 2, m.mlp_madds(), m.mlp[0].in_features - 12 - m.n_levels,
                " + ".join("L(%d, %d, %d/%d%s)" % (g["shift"], g["ch"], g["bits"], g["low_bits"], ", blend" if g["blend"] else "") for g in layers)))
        return
    seed, steps = int(os.environ.get("SEED", "0")), int(os.environ.get("STEPS", "96000"))
    hidden = [int(v) for v in os.environ.get("HIDDEN", "64,64").split(",")]
    batch = int(os.environ.get("BATCH", "16384"))
    decay, center, out_norm = float(os.environ.get("DECAY", "2")), os.environ.get("CENTER") == "1", os.environ.get("OUTNORM") == "1"
    more = ("" if hidden == [64, 64] else "_h" + "-".join(str(v) for v in hidden)) + ("" if batch == 16384 else "_b%dk" % (batch // 1024))
    more += ("" if decay == 2 else "_d%g" % decay) + ("_ctr" if center else "") + ("_on" if out_norm else "")
    freeze, ste = float(os.environ.get("FREEZE", "0")), float(os.environ.get("STE", "0"))
    more += ("_fz%g" % freeze if freeze else "") + ("_ste%g" % ste if ste else "")
    far, head = int(os.environ.get("FAR", "0")), [float(v) for v in os.environ.get("HEAD", "").split(",") if v]
    more += ("_far%d" % far if far else "") + ("_hd" + "-".join("%g" % v for v in head) if head else "")
    lr_grid, rtx_init = float(os.environ.get("LRGRID", "0.06")), os.environ.get("RTXINIT") == "1"
    more += ("" if lr_grid == 0.06 else "_lg%g" % lr_grid) + ("_ri" if rtx_init else "")
    done = {json.loads(line)["name"] for line in open(RUNS)} if os.path.exists(RUNS) else set()
    for key in sys.argv[2:]:
        for layout in sys.argv[1].split(","):
            name = "p19_%s_%s%s%s%s" % (key, layout, "_seed%d" % seed if seed else "", "" if steps == 96000 else "_s%dk" % (steps // 1000), more)
            if name in done:
                continue
            run_mip({"name": name, "layers": LAYOUTS[layout], "layout": layout, "batch": batch, "steps": steps, "lr_grid": lr_grid, "lr_mlp": 0.005,
                     "latent_init": "normal" if rtx_init else None, "he_init": rtx_init,
                     "mip_decay": decay, "center": center, "out_norm": out_norm, "freeze_at": freeze, "ste_from": ste, "far_from": far, "mip_head": head or None, "seed": seed,
                     **({"save_folder": "out/" + name} if os.environ.get("SAVE") == "1" else {}), **QUALITY, "hidden": hidden, **material(key)})


if __name__ == "__main__":
    main()
