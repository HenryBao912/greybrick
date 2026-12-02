"""Two decoders on one set of latents (P11.3): the usual MLP plus a separate small one.

The small MLP is 1,128 weights, about 0.1% of a 2K file, so storing it next to the big one is
almost free. What matters is that both read the SAME latents: one file, two decode costs.
"""
import torch.nn as nn

from ntc.model import Codec, HardGELU
from ntc.quant import QLinear


class TwoDecoderCodec(Codec):
    def __init__(self, cfg, height, width):
        super().__init__(cfg, height, width)
        in_dim = self.mlp[0].in_features
        layers = []
        for h in cfg["aux_hidden"]:
            layers += [QLinear(in_dim, h), HardGELU()]
            in_dim = h
        layers.append(QLinear(in_dim, self.out_ch))
        self.aux = nn.Sequential(*layers)   # the cheap decoder
        self.use_aux = False                # True: decode with the cheap decoder

    def forward(self, x, y):
        return self.aux(self.features(x, y)) if self.use_aux else super().forward(x, y)

    def aux_madds(self):
        return sum(m.in_features * m.out_features for m in self.aux if isinstance(m, nn.Linear))
