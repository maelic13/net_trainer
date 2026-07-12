"""Reference .mnn inference in numpy — the consumer for Python engines.

Integer math mirrors what C++/Rust engines implement (docs/mnn_format.md):

    acc[p]  = ft_b + sum(ft_w[f] for f in active_features(p))   # int32
    a[p]    = clamp(acc[p], 0, QA)
    s       = sum(a[us]^2 * out_w[:h]) + sum(a[them]^2 * out_w[h:])
    cp_stm  = (s // QA + out_b) * SCALE // (QA * QB)

Python engines evaluate full boards (no incremental accumulator needed at
python speeds); C++/Rust engines keep acc[] updated on make/unmake.
"""
from __future__ import annotations

import struct

import chess
import numpy as np

from .features import NUM_FEATURES, board_features

MAGIC = b"MNN1"


class MnnNetwork:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            if f.read(4) != MAGIC:
                raise ValueError("not an MNN1 file")
            arch, act, h, qa, qb, scale = struct.unpack("<BBHHHH", f.read(10))
            if arch != 1 or act != 1:
                raise ValueError(f"unsupported arch/activation: {arch}/{act}")
            self.hidden, self.qa, self.qb, self.scale = h, qa, qb, scale
            self.ft_w = np.frombuffer(f.read(NUM_FEATURES * h * 2), "<i2").reshape(
                NUM_FEATURES, h).astype(np.int32)
            self.ft_b = np.frombuffer(f.read(h * 2), "<i2").astype(np.int32)
            self.out_w = np.frombuffer(f.read(2 * h * 2), "<i2").astype(np.int64)
            self.out_b = struct.unpack("<i", f.read(4))[0]

    def evaluate(self, board: chess.Board) -> int:
        """Centipawns from the side-to-move's point of view."""
        us, them = board_features(board)
        acc_us = self.ft_b + self.ft_w[us].sum(axis=0)
        acc_th = self.ft_b + self.ft_w[them].sum(axis=0)
        a = np.concatenate([acc_us, acc_th]).clip(0, self.qa).astype(np.int64)
        s = int((a * a * self.out_w).sum())
        return (s // self.qa + self.out_b) * self.scale // (self.qa * self.qb)

    def evaluate_fen(self, fen: str) -> int:
        return self.evaluate(chess.Board(fen))
