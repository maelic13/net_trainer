"""The NNUE model: chess768 -> (hidden x2, perspective) -> 1, SCReLU.

Float-space conventions (mirrored exactly by the quantized .mnn format):
  - the feature transformer is shared by both perspectives
  - hidden activation: SCReLU(x) = clamp(x, 0, 1)^2
  - the raw output is in units of cp / SCALE (SCALE = 400): cp = out * 400
"""
from __future__ import annotations

import torch
from torch import nn

from .features import NUM_FEATURES

SCALE = 400
QA = 255
QB = 64


class Nnue(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.hidden = hidden
        self.ft = nn.EmbeddingBag(NUM_FEATURES, hidden, mode="sum")
        self.ft_bias = nn.Parameter(torch.zeros(hidden))
        self.out = nn.Linear(2 * hidden, 1)
        nn.init.uniform_(self.ft.weight, -0.05, 0.05)

    def forward(self, us_idx, offsets, them_idx):
        acc_us = self.ft(us_idx, offsets) + self.ft_bias
        acc_th = self.ft(them_idx, offsets) + self.ft_bias
        h = torch.cat([acc_us, acc_th], dim=1).clamp(0.0, 1.0).pow(2)
        return self.out(h).squeeze(1)

    @torch.no_grad()
    def clip_weights(self) -> None:
        """Keep weights inside the quantized format's representable range."""
        self.ft.weight.clamp_(-(32767 / QA), 32767 / QA)
        self.ft_bias.clamp_(-(32767 / QA), 32767 / QA)
        self.out.weight.clamp_(-(32767 / QB), 32767 / QB)
