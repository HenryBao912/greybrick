"""Phase 2 items 3 and 4: positional encoding, and learned interpolation (concatenate 4 neighbours).

Item 3 hypothesis: several texels share a grid cell, so telling the MLP where the texel sits
inside the cell lets it make detail finer than the grid.
Item 4 hypothesis: giving the MLP the 4 neighbouring latent vectors lets it learn a better blend
than bilinear. It needs the positional encoding to know where between the 4 it is. Equal bpp,
but the first layer gets 4x the inputs: more multiply-adds.
Also here: seed repeats of the base (noise floor) and a longer freeze-and-fine-tune ending.
"""
import copy

from best import GRIDS, KW
from common import cfg, run_configs

concat = copy.deepcopy(GRIDS)
concat[0]["concat"] = True
run_configs([
    cfg("p2_3_posenc_off", GRIDS, **KW),
    cfg("p2_3_posenc_on", GRIDS, posenc=True, **KW),
    cfg("p2_4_concat4_posenc", concat, posenc=True, **KW),
    cfg("p2_4_concat4_no_posenc", concat, **KW),
    cfg("p2_3_base_seed1", GRIDS, seed=1, **KW),
    cfg("p2_3_base_seed2", GRIDS, seed=2, **KW),
    cfg("p2_3_finetune20", GRIDS, noise=True, finetune_frac=0.2),
])
